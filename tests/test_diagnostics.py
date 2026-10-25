"""Physical snapshot replay and force-trace checks, not serialization-only tests."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires physical CUDA checks"
)


@pytest.mark.parametrize("ik_reference", ["measured", "command", "bounded", "command_margin"])
def test_complete_snapshot_restores_randomized_dynamics_and_observations(
    object_bank, tmp_path, ik_reference
):
    from boya_blind_grasp.diagnostics import TaskSnapshot, task_arrays
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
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
    assert bool(torch.isfinite(env.qpos).all() & torch.isfinite(env.qvel).all())
    for key, value in task_arrays(env).items():
        # Unused solver allocations can contain NaNs. Compare their exact bits,
        # which is stricter than floating equality and also checks NaN payloads.
        actual_bits = value.contiguous().reshape(-1).view(torch.uint8)
        saved_bits = saved.values[key].contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(actual_bits, saved_bits), key
    second, repeated_reward, _, _, _ = env.step(action)
    torch.testing.assert_close(env.qpos, expected_qpos, rtol=0, atol=2e-6)
    torch.testing.assert_close(env.qvel, expected_qvel, rtol=0, atol=2e-5)
    torch.testing.assert_close(second["student"], first["student"], rtol=0, atol=2e-6)
    torch.testing.assert_close(repeated_reward, reward, rtol=0, atol=2e-6)
    env.config["task"]["gamma_high"] = 0.7
    with pytest.raises(ValueError, match="differ"):
        loaded.restore(env)


@pytest.mark.parametrize("ik_reference", ["measured", "command", "bounded", "command_margin"])
def test_wrist_trace_preserves_dynamics_and_isolates_limit_reaction(object_bank, ik_reference):
    import warp as wp

    from boya_blind_grasp.diagnostics import TaskSnapshot, enable_wrist_trace
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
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


def test_sparse_trace_counter_storage_survives_cuda_graph_capture(object_bank):
    import mujoco

    from boya_blind_grasp.diagnostics import TaskSnapshot, WristTrace
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.model.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    object_bank.config["task"]["palm_ik_reference"] = "command"
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    action = torch.tensor(np.r_[env.reference.open_pose, 0.0], device=env.device).expand(2, 17)
    env.step(action)
    saved = TaskSnapshot.capture(env)
    trace = WristTrace(env)
    address = trace.jacobian_nnz_excess.data_ptr()
    env.wrist_trace = trace
    env._capture_physics()
    saved.restore(env)
    assert trace.jacobian_nnz_excess.data_ptr() == address
    trace.jacobian_nnz_excess.zero_()
    for _ in range(2):
        env.step(action)
        assert 0 <= int(trace.jacobian_nnz_excess) <= env.reference.model.nv


@pytest.mark.parametrize("sparse", [False, True])
def test_trace_ignores_nan_force_in_inactive_solver_rows(object_bank, sparse):
    import mujoco
    import warp as wp

    from boya_blind_grasp.diagnostics import WristTrace
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.model.opt.jacobian = (
        mujoco.mjtJacobian.mjJAC_SPARSE if sparse else mujoco.mjtJacobian.mjJAC_DENSE
    )
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    action = torch.tensor(np.r_[env.reference.open_pose, 0.0], device=env.device).expand(2, 17)
    env.step(action)
    trace = WristTrace(env)
    expected = trace._row_torque(env, (5, 6, 7))
    inactive = trace.rows >= wp.to_torch(env.physics.data.nefc)[:, None]
    wp.to_torch(env.physics.data.efc.force).masked_fill_(inactive, float("nan"))
    trace.begin(env, torch.zeros((env.worlds, 8), device=env.device))
    trace.end(env, 0)
    assert bool(torch.isfinite(trace.values[0]).all())
    torch.testing.assert_close(trace._row_torque(env, (5, 6, 7)), expected)
