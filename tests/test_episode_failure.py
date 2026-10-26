import copy
import json
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.episode_failure import FailureEnd, FailureRegion
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def candidate_bank(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["task"].update(failure_end_mode="failure_reset_v1", physics_dt=.0005,
                          policy_steps=168, palm_ik_reference="command_margin")
    config["simulation"].update(integrator="discrete", mimic_constraint_mode="rigid_ratio_v1",
                                normal_contact_profile="discrete_resolved_v1",
                                mesh_polygon_normal_mode="newell_v1")
    return ObjectBank(tmp_path, config)


def test_legacy_identity_is_unchanged_and_failure_rules_have_distinct_identity(
    object_bank, tmp_path,
):
    config = copy.deepcopy(object_bank.config)
    config["task"]["failure_end_mode"] = "time_limit_only"
    explicit = ObjectBank(tmp_path, config)
    assert explicit.metadata == object_bank.metadata
    config["task"]["failure_end_mode"] = "failure_reset_v1"
    candidate = ObjectBank(tmp_path, config)
    assert candidate.fingerprint != explicit.fingerprint
    assert candidate.metadata["failure_end"]["mode"] == "failure_reset_v1"
    with pytest.raises(ValueError):
        FailureEnd.from_task({"failure_end_mode": "failure_reset_v1",
                              "failure_persistence_seconds": float("nan")})


def test_conservative_bound_contains_sampled_robot_geometry_and_retains_recoverable_objects(
    object_bank,
):
    region = FailureRegion.from_bank(object_bank)
    model, index = object_bank.model, object_bank.index
    data, rng = mujoco.MjData(model), np.random.default_rng(11)
    for _ in range(32):
        joints = model.dof_jntid[np.r_[index.palm_dofs, index.finger_dofs]]
        data.qpos[np.r_[index.palm_qpos, index.finger_qpos]] = rng.uniform(
            model.jnt_range[joints, 0], model.jnt_range[joints, 1])
        mujoco.mj_kinematics(model, data)
        for geom, body in enumerate(model.geom_bodyid):
            if body in index.contact_bodies and model.geom_contype[geom]:
                upper = np.linalg.norm(data.geom_xpos[geom] - region.base) + model.geom_rbound[geom]
                assert upper <= region.contact_reach + 1e-10
    settings = FailureEnd("failure_reset_v1")
    radius = region.object_radii[0]
    # A held object just outside the table edge must not be declared fallen.
    assert region.classify_numpy(np.array([.8, .15, .9]), radius, settings) == 0
    assert region.classify_numpy(np.array([.25, .15, .2]), radius, settings) == 1
    assert region.classify_numpy(np.array([3., .15, .7]), radius, settings) == 2
    assert region.classify_numpy(np.array([.25, .15, .8]), .8, settings,
                                  floor_contact=True) == 1


@pytest.mark.parametrize("reason,position", [(1, [.8, .15, .3]), (2, [3., .15, 1.5])])
def test_cpu_failure_is_terminal_then_ordinary_reset_clears_episode_history(
    object_bank, tmp_path, reason, position,
):
    env = PaperTaskEnv(candidate_bank(object_bank, tmp_path), evaluation=True)
    # Unit-test setup for a lost object, not a task-time rescue operation.
    env.data.qpos[env.index.object_qpos:env.index.object_qpos + 3] = position
    mujoco.mj_forward(env.model, env.data)
    action = np.r_[env.open_pose, 0.]
    _, _, terminated, truncated, _ = env.step(action)
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step(action)
    assert terminated and not truncated and info["failure_reason"] == reason
    assert not info["success"] and env.elapsed == pytest.approx(.168)
    assert np.linalg.norm(env.data.xpos[env.index.object_body] - [.25, .15, .65]) > .1
    with pytest.raises(RuntimeError, match="failed"):
        env.step(action)
    env.reset(variant=0, randomize=False)
    assert env.failure_reason == env.failure_pending == 0 and env.failure_elapsed == 0
    assert env.elapsed == 0 and env.reset_ready and not env.success
    observation = env.observations()["student"].reshape(2, 5, 16)
    np.testing.assert_array_equal(observation[0], np.broadcast_to(
        env.data.qpos[env.index.finger_qpos].astype(np.float32), (5, 16)))


def test_ppo_and_dagger_clear_only_failed_world_memory_and_count_failure(object_bank, tmp_path):
    torch = pytest.importorskip("torch")
    from boya_blind_grasp.learning import CPUVectorTask, OnlineDAgger, TeacherPPO

    bank = candidate_bank(object_bank, tmp_path)
    bank.config["ppo"].update(rollout_steps=2, sequence_length=2, minibatch_worlds=2, epochs=1)
    bank.config["dagger"].update(rollout_steps=2, batch_size=2, buffer_capacity=8)
    env = CPUVectorTask(bank, worlds=2, evaluation=True)
    trainer = TeacherPPO(env, allow_no_prior=True)

    def lose_first_world():
        first = env.envs[0]
        first.data.qpos[first.index.object_qpos:first.index.object_qpos + 3] = [.8, .15, .3]
        first.data.qvel[first.index.object_dof:first.index.object_dof + 6] = 0.
        mujoco.mj_forward(first.model, first.data)

    lose_first_world()
    trainer.actor_hidden.fill_(.5)
    trainer.critic_hidden.fill_(.25)
    rollout = trainer.collect()
    assert rollout["terminated"][-1].tolist() == [True, False]
    assert trainer.progress.fallen_episodes == trainer.progress.failed_episodes == 1
    assert trainer.progress.successful_episodes == 0
    assert not torch.count_nonzero(trainer.actor_hidden[:, 0])
    assert not torch.count_nonzero(trainer.critic_hidden[:, 0])
    assert torch.count_nonzero(trainer.actor_hidden[:, 1])
    assert env.envs[0].elapsed == 0 and env.envs[1].elapsed == pytest.approx(.168)
    trainer.update(rollout)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    student = OnlineDAgger(env, path)
    lose_first_world()
    student.collect()
    assert student.progress.fallen_episodes == 1
    assert not torch.count_nonzero(student.actor_hidden[:, 0])
    assert torch.count_nonzero(student.actor_hidden[:, 1])


def test_checkpoint_cannot_silently_change_failure_rules(object_bank, tmp_path):
    pytest.importorskip("torch")
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    env = CPUVectorTask(object_bank)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    env.config["task"]["failure_end_mode"] = "failure_reset_v1"
    with pytest.raises(ValueError, match="failure termination"):
        load_checkpoint(path, env, require_same_assets=False)


def test_independent_evaluation_records_failed_trial_instead_of_assisted_success(
    object_bank, tmp_path,
):
    pytest.importorskip("torch")
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO
    from boya_blind_grasp.train import evaluate

    env = CPUVectorTask(candidate_bank(object_bank, tmp_path), evaluation=True)
    trainer = TeacherPPO(env, allow_no_prior=True)
    checkpoint = tmp_path / "teacher_eval.pt"
    trainer.save(checkpoint)
    original_reset = env.reset

    def fixture_reset(*args, **kwargs):
        original_reset(*args, **kwargs)
        first = env.envs[0]
        # Controlled test fixture outside the solid tabletop.
        first.data.qpos[first.index.object_qpos:first.index.object_qpos + 3] = [.8, .15, .3]
        first.data.qvel[first.index.object_dof:first.index.object_dof + 6] = 0.
        mujoco.mj_forward(first.model, first.data)
        return env.observations()

    env.reset = fixture_reset
    output = tmp_path / "evaluation"
    evaluate(env, checkpoint, 1, output)
    report = json.loads((output / "evaluation.json").read_text())
    assert report["episodes"][0]["end_reason"] == "fallen"
    assert not report["episodes"][0]["success"]
    assert report["episodes"][0]["episode_seconds"] == pytest.approx(.168)


def test_task_diagnostic_resets_terminal_failures_before_next_policy_step(object_bank, tmp_path):
    pytest.importorskip("torch")
    from boya_blind_grasp.learning import CPUVectorTask
    from boya_blind_grasp.train import task_smoke

    env = CPUVectorTask(candidate_bank(object_bank, tmp_path), evaluation=True)
    original_reset, calls = env.reset, []

    def reset(*args, **kwargs):
        observation = original_reset(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            first = env.envs[0]
            first.data.qpos[first.index.object_qpos:first.index.object_qpos + 3] = [.8, .15, .3]
            first.data.qvel[first.index.object_dof:first.index.object_dof + 6] = 0.
            mujoco.mj_forward(first.model, first.data)
            observation = env.observations()
        return observation

    env.reset = reset
    result = task_smoke(env, .252, tmp_path / "smoke")
    assert len(calls) == 2 and result["finite"]


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_cuda_failure_and_partial_reset_preserve_other_worlds_and_snapshot(object_bank, tmp_path):
    import torch

    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(candidate_bank(object_bank, tmp_path), worlds=4, evaluation=True)
    env.qpos[0, env.index.object_qpos] = .8
    env.qpos[0, env.index.object_qpos + 2] = .3
    env.qpos[1, env.index.object_qpos] = 3.
    env.qpos[1, env.index.object_qpos + 2] = 1.5
    env.physics.mw.forward(env.physics.model, env.physics.data)
    action = torch.zeros((4, 17), device=env.device)
    action[:, :16] = env.open_pose
    for _ in range(2):
        _, _, terminated, truncated, info = env.step(action)
    assert terminated.tolist() == [True, True, False, False]
    assert not truncated.any()
    assert info["failure_reason"].tolist() == [1, 2, 0, 0]
    snapshot = TaskSnapshot.capture(env)
    env.failure_elapsed.zero_()
    snapshot.restore(env)
    assert env.failure_elapsed[0] >= .168 - 1e-6
    preserved = {name: getattr(env, name)[2:].clone() for name in (
        "qpos", "qvel", "ctrl", "phase", "palm_command", "finger_command",
        "history_q", "history_error", "failure_elapsed", "failure_pending", "failure_reason")}
    env.reset(terminated, variant=0, randomize=False)
    for name, value in preserved.items():
        torch.testing.assert_close(getattr(env, name)[2:], value, atol=0, rtol=0)
    assert not env.failure_reason.any() and not env.failure_elapsed.any()
    assert env.elapsed[:2].tolist() == [0., 0.]
    env.step(action)
