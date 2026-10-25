"""Accepted reset states must be stationary under real simulation dynamics."""

import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.settling import (
    ResetNotSettledError,
    Settling,
    spawn_clearance,
    within_pose_window,
)
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def test_cpu_direct_placement_touches_table_with_zero_initial_velocity(object_bank, monkeypatch):
    env = PaperTaskEnv(object_bank, evaluation=True)
    original = mujoco.mj_step
    initial = []

    def inspect_first_step(model, data):
        if not initial:
            address = env.index.object_qpos
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, data.qpos[address + 3 : address + 7])
            vertices = env.variant.vertices @ rotation.reshape(3, 3).T
            lowest = float(vertices[:, 2].min() + data.qpos[address + 2])
            table = model.geom("table").id
            top = model.geom_pos[table, 2] + model.geom_size[table, 2]
            assert lowest == pytest.approx(top, abs=1e-8)
            np.testing.assert_array_equal(data.qvel[-6:], 0)
            initial.append(True)
        original(model, data)

    monkeypatch.setattr(mujoco, "mj_step", inspect_first_step)
    env.reset(variant=0, randomize=False)
    assert initial


@pytest.mark.parametrize("value", [-0.001, float("nan")])
def test_spawn_clearance_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="Spawn clearance"):
        spawn_clearance({"spawn_clearance": value})


def test_legacy_missing_spawn_clearance_preserves_original_drop_height():
    assert spawn_clearance({}) == 0.001


def test_cpu_reset_waits_for_stationary_object_and_starts_clock_after_acceptance(object_bank):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    settings = Settling.from_task(env.task)
    velocity = env.data.qvel[env.index.object_dof : env.index.object_dof + 6]
    assert np.linalg.norm(velocity[:3]) <= settings.linear_speed
    assert np.linalg.norm(velocity[3:]) <= settings.angular_speed
    assert env.settling_steps * env.task["physics_dt"] >= settings.hold
    assert env.elapsed == env.data.time == env.physics_steps == 0
    np.testing.assert_array_equal(env.object_estimate, env.data.xpos[env.index.object_body])
    initial = env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3].copy()
    for _ in range(200):
        mujoco.mj_step(env.model, env.data)
    actual = env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3]
    assert np.linalg.norm(actual - initial) < 0.001


def test_cpu_unsettled_reset_times_out_without_hiding_velocity_and_refuses_policy_step(
    object_bank, monkeypatch
):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.task["settle_max_seconds"] = 0.35
    original = mujoco.mj_step

    def disturbed(model, data):
        data.qfrc_applied[env.index.object_dof] = 10 * model.body_mass[env.index.object_body]
        original(model, data)

    monkeypatch.setattr(mujoco, "mj_step", disturbed)
    with pytest.raises(ResetNotSettledError, match="test_cube"):
        env.reset(variant=0, randomize=False)
    assert not env.reset_ready
    assert abs(env.data.qvel[env.index.object_dof]) > env.task["settle_linear_speed"]
    with pytest.raises(ResetNotSettledError, match="accepted initial state"):
        env.step(np.r_[env.open_pose, 0])


def test_legacy_config_keeps_fixed_settling_for_historical_replay(object_bank):
    object_bank.config["task"].pop("settle_mode")
    env = PaperTaskEnv(object_bank, evaluation=True)
    assert env.settling_steps == 200
    assert Settling.from_task(env.task).mode == "fixed"


def test_every_selectable_mesh_has_hull_and_polygon_data_with_unchanged_body_inertia(
    object_bank, tmp_path
):
    legacy = copy.deepcopy(object_bank.config)
    legacy["task"]["settle_mode"] = "fixed"
    legacy["objects"].pop("collision_mesh_compilation")
    old_bank = ObjectBank(tmp_path, legacy)
    assert "collision_mesh_compilation" not in old_bank.metadata
    assert "object_inertia_source" not in old_bank.metadata
    assert old_bank.model.mesh_graphadr[old_bank.variants[1].mesh_id] == -1
    for new, old in zip(object_bank.variants, old_bank.variants, strict=True):
        assert object_bank.model.mesh_graphadr[new.mesh_id] >= 0
        assert object_bank.model.mesh_polynum[new.mesh_id] >= 4
        for name in old.body:
            np.testing.assert_array_equal(new.body[name], old.body[name])
        np.testing.assert_array_equal(new.dof_invweight, old.dof_invweight)
        np.testing.assert_allclose(new.vertices, old.vertices, atol=1e-7)


def test_switched_mesh_settles_like_independently_compiled_mesh(object_bank, tmp_path):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(variant=1, randomize=False)
    single = PaperTaskEnv(ObjectBank(tmp_path, object_bank.config, scales=[0.8]), evaluation=True)
    single.reset(variant=0, randomize=False)
    np.testing.assert_allclose(env.data.qpos[-7:], single.data.qpos[-7:], atol=1e-7)
    np.testing.assert_allclose(env.data.qvel[-6:], single.data.qvel[-6:], atol=1e-7)
    assert env.data.ncon == single.data.ncon == 4


@pytest.mark.parametrize(
    "key,value",
    [
        ("settle_linear_speed", 0),
        ("settle_angular_speed", float("nan")),
        ("settle_max_seconds", 0.1),
        ("settle_hold_seconds", -0.1),
    ],
)
def test_stationary_acceptance_rejects_invalid_settings(object_bank, key, value):
    object_bank.config["task"][key] = value
    with pytest.raises(ValueError, match="stationary reset"):
        Settling.from_task(object_bank.config["task"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("settle_pose_window_seconds", 0),
        ("settle_position_tolerance", float("nan")),
        ("settle_rotation_tolerance", 4),
        ("settle_max_seconds", 1),
    ],
)
def test_pose_acceptance_rejects_invalid_settings(object_bank, key, value):
    object_bank.config["task"].update(settle_mode="pose_window_v1", **{key: value})
    with pytest.raises(ValueError, match="pose-window reset"):
        Settling.from_task(object_bank.config["task"])


def test_pose_window_quaternion_sign_and_small_motion(object_bank):
    task = dict(object_bank.config["task"], settle_mode="pose_window_v1")
    settings = Settling.from_task(task)
    reference = np.array([0.0, 0, 0, 1, 0, 0, 0])
    samples = np.tile(reference, (4, 1))
    samples[0, 3] = -1
    samples[1, 0] = 0.0004
    samples[2, 0] = 0.0006
    angle = np.deg2rad(0.6)
    samples[3, 3:5] = np.cos(angle / 2), np.sin(angle / 2)
    np.testing.assert_array_equal(
        within_pose_window(samples, reference, settings), [True, True, False, False]
    )


def test_cpu_pose_reset_waits_full_window_and_keeps_measured_velocity(object_bank, monkeypatch):
    object_bank.config["task"]["settle_mode"] = "pose_window_v1"
    original = mujoco.mj_step
    last = []

    def capture(model, data):
        original(model, data)
        last[:] = [data.qvel.copy()]

    monkeypatch.setattr(mujoco, "mj_step", capture)
    env = PaperTaskEnv(object_bank, evaluation=True)
    assert env.settling_steps * env.task["physics_dt"] >= 2
    assert env.elapsed == env.data.time == 0
    np.testing.assert_array_equal(env.data.qvel, last[0])
    np.testing.assert_array_equal(env.object_estimate, env.data.xpos[env.index.object_body])


def test_cpu_pose_reset_rejects_continuously_moving_object(object_bank, monkeypatch):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.task.update(settle_mode="pose_window_v1", settle_max_seconds=2.1)
    original = mujoco.mj_step

    def disturbed(model, data):
        data.qfrc_applied[env.index.object_dof] = 10 * model.body_mass[env.index.object_body]
        original(model, data)

    monkeypatch.setattr(mujoco, "mj_step", disturbed)
    with pytest.raises(ResetNotSettledError):
        env.reset(variant=0, randomize=False)
    assert not env.reset_ready


def test_cpu_pose_accepts_scripted_micro_motion_despite_speed_spikes(object_bank, monkeypatch):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.task["settle_mode"] = "pose_window_v1"
    samples = []

    def oscillate(model, data):
        # A specified measurement trace isolates the acceptance rule from the
        # contact solver. Physical settling/moving-object tests are separate.
        data.time += model.opt.timestep
        phase = 2 * np.pi * 100 * data.time
        data.qpos[env.index.object_qpos] = 0.25 + 0.00001 * np.sin(phase)
        data.qvel[env.index.object_dof] = 0.00001 * 2 * np.pi * 100 * np.cos(phase)
        samples.append(data.qvel[env.index.object_dof : env.index.object_dof + 6].copy())

    monkeypatch.setattr(mujoco, "mj_step", oscillate)
    env.reset(variant=0, randomize=False)
    velocity = np.asarray(samples)
    speed_quiet = (np.linalg.norm(velocity[:, :3], axis=-1) <= 0.002) & (
        np.linalg.norm(velocity[:, 3:], axis=-1) <= 0.02
    )
    longest = run = 0
    for quiet in speed_quiet:
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    assert np.linalg.norm(velocity[:, :3], axis=-1).max() > 0.002
    assert longest * env.task["physics_dt"] < 0.2
    assert env.reset_ready and env.settling_steps * env.task["physics_dt"] >= 2
    np.testing.assert_array_equal(env.data.qvel[-6:], samples[-1])


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Physical CUDA check")
@pytest.mark.parametrize("mode", ["stationary_v1", "pose_window_v1"])
def test_gpu_stationary_reset_preserves_accepted_states_and_other_episode(
    object_bank,
    monkeypatch,
    mode,
):
    torch = pytest.importorskip("torch")
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["settle_mode"] = mode
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    original = env.physics.step
    inspected = []

    def inspect_placement():
        if not inspected:
            bottom = env.vertices[0, :, 2].min()
            lowest = env.qpos[:, env.index.object_qpos + 2] + bottom
            table = env.reference.model.geom("table").id
            top = env.reference.model.geom_pos[table, 2] + env.reference.model.geom_size[table, 2]
            torch.testing.assert_close(lowest, torch.full_like(lowest, top), rtol=0, atol=2e-6)
            assert torch.count_nonzero(env.qvel[:, -6:]) == 0
            inspected.append(True)
        original()

    monkeypatch.setattr(env.physics, "step", inspect_placement)
    env.reset(variant=0, randomize=False)
    assert inspected
    settings = Settling.from_task(env.task)
    velocity = env.qvel[:, env.index.object_dof : env.index.object_dof + 6]
    if mode == "stationary_v1":
        assert bool(
            (torch.linalg.vector_norm(velocity[:, :3], dim=-1) <= settings.linear_speed).all()
        )
        assert bool(
            (torch.linalg.vector_norm(velocity[:, 3:], dim=-1) <= settings.angular_speed).all()
        )
    else:
        assert bool((env.settling_steps * env.task["physics_dt"] >= settings.hold).all())
    assert bool(env.reset_ready.all())
    assert bool((env.elapsed == 0).all())
    before_qpos, before_qvel = env.qpos[0].clone(), env.qvel[0].clone()
    env.reset([False, True], variant=1, randomize=False)
    torch.testing.assert_close(env.qpos[0], before_qpos, rtol=0, atol=0)
    torch.testing.assert_close(env.qvel[0], before_qvel, rtol=0, atol=0)
    assert bool(env.reset_ready.all())


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Physical CUDA check")
@pytest.mark.parametrize("mode", ["stationary_v1", "pose_window_v1"])
def test_gpu_failed_partial_reset_preserves_other_world_and_refuses_policy_step(
    object_bank,
    monkeypatch,
    mode,
):
    torch = pytest.importorskip("torch")
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["settle_mode"] = mode
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    env.reset(variant=0, randomize=False)
    before_qpos, before_qvel = env.qpos[0].clone(), env.qvel[0].clone()
    env.task["settle_max_seconds"] = 0.35 if mode == "stationary_v1" else 2.1
    original = env.physics.step

    def disturbed():
        env.applied_force[1, env.index.object_dof] = 1.0
        original()

    monkeypatch.setattr(env.physics, "step", disturbed)
    with pytest.raises(ResetNotSettledError, match="test_cube"):
        env.reset([False, True], variant=0, randomize=False)
    torch.testing.assert_close(env.qpos[0], before_qpos, rtol=0, atol=0)
    torch.testing.assert_close(env.qvel[0], before_qvel, rtol=0, atol=0)
    assert env.reset_ready.tolist() == [True, False]
    assert int(env.settling_steps[1]) == round(
        env.task["settle_max_seconds"] / env.task["physics_dt"]
    )
    action = torch.zeros((2, 17), device=env.device)
    with pytest.raises(ResetNotSettledError, match="unaccepted worlds"):
        env.step(action)
