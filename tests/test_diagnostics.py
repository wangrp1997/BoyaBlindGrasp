"""Physical snapshot replay and force-trace checks, not serialization-only tests."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires physical CUDA checks"
)


def test_complete_snapshot_restores_randomized_dynamics_and_observations(object_bank, tmp_path):
    from boya_blind_grasp.diagnostics import TaskSnapshot, task_arrays
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, seed=3)
    env.randomization["disturbance_probability"] = 1.0
    action = torch.tensor(np.r_[env.reference.open_pose, 0.8], device=env.device).expand(2, 17)
    env.step(action)  # Capture production graph before the snapshot.
    saved = TaskSnapshot.capture(env)
    saved.save(tmp_path / "snapshot.npz")
    first, reward, _, _, _ = env.step(action)
    expected_qpos, expected_qvel = env.qpos.clone(), env.qvel.clone()
    # Prove reset/randomized model changes are undone along with physics state.
    env.reset(variant=1)
    loaded = TaskSnapshot.load(tmp_path / "snapshot.npz", env.device)
    loaded.restore(env)
    for key, value in task_arrays(env).items():
        torch.testing.assert_close(value, saved.values[key], rtol=0, atol=0)
    second, repeated_reward, _, _, _ = env.step(action)
    torch.testing.assert_close(env.qpos, expected_qpos, rtol=0, atol=2e-6)
    torch.testing.assert_close(env.qvel, expected_qvel, rtol=0, atol=2e-5)
    torch.testing.assert_close(second["student"], first["student"], rtol=0, atol=2e-6)
    torch.testing.assert_close(repeated_reward, reward, rtol=0, atol=2e-6)
    env.config["task"]["gamma_high"] = 0.7
    with pytest.raises(ValueError, match="differ"):
        loaded.restore(env)


def test_wrist_trace_preserves_dynamics_and_isolates_limit_reaction(object_bank):
    import warp as wp

    from boya_blind_grasp.diagnostics import TaskSnapshot, enable_wrist_trace
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, evaluation=True)
    action = torch.tensor(np.r_[env.reference.open_pose, 0.0], device=env.device).expand(2, 17)
    env.step(action)
    # Approach a real limit with nonzero outward velocity, without deleting DoF.
    env.qpos[:, env.palm_qpos[-1]] = env.palm_limits[-1, 0] + np.deg2rad(1)
    env.qvel[:, env.palm_dofs[-1]] = -0.5
    env.palm_command[:, -1] = env.palm_limits[-1, 0]
    env.ctrl[:, env.palm_act[-1]] = env.palm_limits[-1, 0]
    env.physics.mw.forward(env.physics.model, env.physics.data)
    saved = TaskSnapshot.capture(env)
    env.step(action)
    expected = env.qpos.clone()
    saved.restore(env)
    trace = enable_wrist_trace(env)
    env.step(action)
    torch.testing.assert_close(env.qpos, expected, rtol=0, atol=3e-6)
    assert bool(torch.isfinite(trace.values).all())
    torque = trace.values[..., trace.names.index("limit_torque")]
    assert float(torque[:, :, 1].max()) > 0.01
    # J^T f for joint-limit rows has exactly one nonzero at that joint's DoF.
    d = env.physics.data
    if env.physics.model.is_sparse:
        assert wp.to_torch(d.efc.J).shape[1] == 1
    else:
        assert wp.to_torch(d.efc.J).shape[-1] == env.reference.model.nv
