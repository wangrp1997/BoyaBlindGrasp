import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def test_explicit_initial_estimate_preserves_legacy_asset_identity(object_bank, tmp_path):
    original = copy.deepcopy(object_bank.metadata)
    config = copy.deepcopy(object_bank.config)
    config["task"]["arm_reach_mode"] = "initial_estimate"
    explicit = ObjectBank(tmp_path, config)
    assert explicit.metadata == original
    config["task"]["arm_reach_mode"] = "tracked_estimate_v1"
    tracked = ObjectBank(tmp_path, config)
    assert tracked.fingerprint != explicit.fingerprint
    assert tracked.metadata["arm_reach_mode"] == "tracked_estimate_v1"


@pytest.mark.parametrize("mode", ["initial_estimate", "tracked_estimate_v1"])
def test_cpu_arm_estimate_refresh_leaves_state_and_hand_observation_unchanged(object_bank, mode):
    object_bank.config["task"]["arm_reach_mode"] = mode
    env = PaperTaskEnv(object_bank, evaluation=True)
    original_estimate, original_target = env.object_estimate.copy(), env.reach_position.copy()
    # Unit-test displacement, not a task reset rule.
    env.data.qpos[env.index.object_qpos + 1] += .08
    mujoco.mj_forward(env.model, env.data)
    state = {name: getattr(env.data, name).copy() for name in ("qpos", "qvel", "ctrl")}
    observation = env.observations()["student"].copy()
    lift, goal = env.lift_position.copy(), env.goal.copy()
    env.refresh_reach_estimate()
    for name, value in state.items():
        np.testing.assert_array_equal(getattr(env.data, name), value)
    np.testing.assert_array_equal(env.observations()["student"], observation)
    np.testing.assert_array_equal(env.lift_position, lift)
    np.testing.assert_array_equal(env.goal, goal)
    delta = np.array([0., .08, 0.]) if mode == "tracked_estimate_v1" else 0.
    np.testing.assert_allclose(env.object_estimate, original_estimate + delta, atol=1e-12)
    np.testing.assert_allclose(env.reach_position, original_target + delta, atol=1e-12)
    if mode == "tracked_estimate_v1":
        previous = env.reach_position.copy()
        env.data.qpos[env.index.object_qpos + 2] = .1  # Below table: do not follow a fallen object.
        mujoco.mj_forward(env.model, env.data)
        env.refresh_reach_estimate()
        np.testing.assert_array_equal(env.reach_position, previous)


def test_checkpoint_rejects_cross_arm_estimate_mode_even_when_assets_are_relaxed(
    object_bank, tmp_path
):
    pytest.importorskip("torch")
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    env = CPUVectorTask(object_bank)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "initial.pt"
    trainer.save(path)
    env.config["task"]["arm_reach_mode"] = "tracked_estimate_v1"
    with pytest.raises(ValueError, match="arm reach estimate"):
        load_checkpoint(path, env, require_same_assets=False)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_gpu_tracker_matches_cpu_and_preserves_other_world_offset_on_reset(object_bank, tmp_path):
    import torch

    from boya_blind_grasp.warp_task import WarpTask

    config = copy.deepcopy(object_bank.config)
    config["task"].update(arm_reach_mode="tracked_estimate_v1",
                          physics_dt=.0005, policy_steps=168,
                          palm_ik_reference="command_margin")
    config["simulation"].update(integrator="discrete", mimic_constraint_mode="rigid_ratio_v1",
                                normal_contact_profile="discrete_resolved_v1",
                                mesh_polygon_normal_mode="newell_v1")
    object_bank = ObjectBank(tmp_path, config)
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    baseline_offset = env.reach_offset_world[0].clone()
    env.reset(torch.tensor([False, True], device=env.device), variant=1, randomize=False)
    torch.testing.assert_close(env.reach_offset_world[0], baseline_offset, atol=0, rtol=0)
    initial_goal, initial_lift = env.goal.clone(), env.lift_position.clone()
    before_estimate, before_target = env.object_estimate.clone(), env.reach_position.clone()
    env.qpos[:, env.index.object_qpos + 1] += .08
    env.physics.mw.forward(env.physics.model, env.physics.data)
    saved = {name: getattr(env, name).clone() for name in ("qpos", "qvel", "ctrl")}
    observation = env.observations()["student"].clone()
    env.refresh_reach_estimate()
    delta = torch.tensor([0., .08, 0.], device=env.device)
    torch.testing.assert_close(env.object_estimate, before_estimate + delta, atol=1e-6, rtol=0)
    torch.testing.assert_close(env.reach_position, before_target + delta, atol=1e-6, rtol=0)
    torch.testing.assert_close(env.goal, initial_goal, atol=0, rtol=0)
    torch.testing.assert_close(env.lift_position, initial_lift, atol=0, rtol=0)
    torch.testing.assert_close(env.observations()["student"], observation, atol=0, rtol=0)
    for name, value in saved.items():
        torch.testing.assert_close(getattr(env, name), value, atol=0, rtol=0)
    env.qpos[1, env.index.object_qpos + 2] = .1
    env.physics.mw.forward(env.physics.model, env.physics.data)
    previous = env.reach_position[1].clone()
    env.refresh_reach_estimate()
    torch.testing.assert_close(env.reach_position[1], previous, atol=0, rtol=0)
    env.qpos[1, env.index.object_qpos + 2] = saved["qpos"][1, env.index.object_qpos + 2]
    env.physics.mw.forward(env.physics.model, env.physics.data)
    action = torch.zeros((2, 17), device=env.device)
    action[:, :16] = torch.tensor(env.reference.open_pose, device=env.device)
    _, _, _, _, info = env.step(action)  # Include actual CUDA graph execution.
    torch.testing.assert_close(env.active_goal, env.reach_position, atol=0, rtol=0)
    assert bool((info["wrist_limit_violation_rad"] == 0).all())
