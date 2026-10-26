"""Verify that launch batching preserves acceptance and partial-episode state."""

import copy
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="Physical CUDA reset comparison")


@pytest.mark.parametrize("mode", ["stationary_v1", "pose_window_v1"])
def test_captured_reset_matches_eager_and_preserves_other_episode(object_bank, tmp_path, mode):
    import torch

    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.warp_task import WarpTask

    config = copy.deepcopy(object_bank.config)
    config["task"].update(settle_mode=mode, physics_dt=.0005, policy_steps=168)
    config["simulation"].update(integrator="discrete", mimic_constraint_mode="rigid_ratio_v1",
                                normal_contact_profile="discrete_resolved_v1",
                                mesh_polygon_normal_mode="newell_v1")
    bank = ObjectBank(tmp_path, config)
    env = WarpTask(bank, worlds=4, evaluation=True, capture_physics=False, capture_reset=False)
    variants = torch.tensor([0, 1, 0, 1], device=env.device)
    saved = TaskSnapshot.capture(env)
    expected = env.reset(variant=variants, randomize=False)
    fields = ("qpos", "qvel", "ctrl", "history_q", "history_error", "elapsed", "phase",
              "engaged", "settling_steps", "reset_ready", "finger_command", "palm_command")
    expected_state = {name: getattr(env, name).clone() for name in fields}
    saved.restore(env)
    env.capture_reset = True
    actual = env.reset(variant=variants, randomize=False)
    assert env.last_reset_profile["capture_wall_seconds"] > 0
    assert env.last_reset_profile["acceptance_check_interval"] == 1
    for name, value in expected_state.items():
        # Residual solver velocities can differ with GPU launch order.
        # Use the existing diagnostic velocity tolerance; pose, acceptance
        # steps and all untouched-world checks retain their tight bounds.
        tolerance = 2e-5 if name == "qvel" else 2e-6
        torch.testing.assert_close(getattr(env, name), value, atol=tolerance, rtol=0)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, atol=2e-6, rtol=0)

    # Advance a real episode before resetting only alternating worlds.
    action = torch.zeros((env.worlds, 17), device=env.device)
    action[:, :16] = env.open_pose
    env.step(action)
    mask = torch.tensor([False, True, False, True], device=env.device)
    before = {name: getattr(env, name)[~mask].clone() for name in fields}
    saved = TaskSnapshot.capture(env)
    env.capture_reset = False
    env.reset(mask, variant=variants.flip(0), randomize=False)
    expected_state = {name: getattr(env, name).clone() for name in fields}
    saved.restore(env)
    env.capture_reset = True
    env.reset(mask, variant=variants.flip(0), randomize=False)
    assert env.last_reset_profile["capture_wall_seconds"] == 0
    for name, value in expected_state.items():
        # Residual solver velocities can differ with GPU launch order.
        # Use the existing diagnostic velocity tolerance; pose, acceptance
        # steps and all untouched-world checks retain their tight bounds.
        tolerance = 2e-5 if name == "qvel" else 2e-6
        torch.testing.assert_close(getattr(env, name), value, atol=tolerance, rtol=0)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name)[~mask], value, atol=0, rtol=0)
    assert env.reset_ready.all()
    assert np.all(env.settling_steps.cpu().numpy() >= 1)


def test_captured_window_rejects_motion_inside_a_launch_block(object_bank, monkeypatch):
    import warp as wp

    from boya_blind_grasp.settling import ResetNotSettledError
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"].update(settle_mode="pose_window_v1", settle_max_seconds=2.1)
    env = WarpTask(object_bank, worlds=2, evaluation=True, capture_reset=True)
    address = env.index.object_qpos
    dt = env.task["physics_dt"]
    origin = env.qpos[:, address:address + 7].clone()
    time = wp.to_torch(env.physics.data.time)
    env.task["spawn_clearance"] = .001
    # Synthetic acceptance sequence: no force/physics claim. A brief 2mm
    # excursion at .503s returns before the .510s host completion check.
    # An endpoint-only check would miss it and accept at 2s; every-substep
    # acceptance must reject the 2.1s deadline. Time is Warp state, so graph
    # setup must restore it together with the acceptance counter.
    def samples(model, data):
        time.add_(dt)
        pose = origin.clone()
        pose[:, 0].add_(((time >= .503) & (time < .505)).float() * .002)
        env.qpos[:, address:address + 7].copy_(pose)
        env.qvel.zero_()

    monkeypatch.setattr(env.physics.mw, "step", samples)
    with pytest.raises(ResetNotSettledError):
        env.reset(variant=0, randomize=False)
    assert env._reset_graph.graph is not None
    assert env.last_reset_profile["substeps_submitted"] == round(2.1 / dt)
    assert not env.reset_ready.any()
