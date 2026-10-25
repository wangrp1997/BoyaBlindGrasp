"""Saturated wrist axes must not discard a feasible palm task."""

import numpy as np
import pytest

from boya_blind_grasp.control import saturated_dls


def test_saturated_axis_reallocates_motion_and_releases_for_inward_motion():
    jacobian = np.c_[np.eye(6), np.zeros((6, 2))]
    jacobian[0, 6] = 1
    reference = np.zeros(8)
    lower, upper = np.full(8, -2.0), np.full(8, 2.0)
    upper[6] = 0  # A wrist is already at its upper command limit.
    twist = np.array([1.0, 0, 0, 0, 0, 0])
    inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + 0.05**2 * np.eye(6))
    discarded = np.clip(inverse @ twist, lower, upper)
    reallocated = saturated_dls(jacobian, twist, reference, lower, upper)
    assert np.linalg.norm(jacobian @ reallocated - twist) < 0.01
    assert np.linalg.norm(jacobian @ discarded - twist) > 0.49
    assert reallocated[6] == 0
    assert reallocated[0] > 0.99
    inward = saturated_dls(jacobian, -twist, reference, lower, upper)
    assert inward[6] < -0.49  # The wrist remains an active control axis.
    assert inward[0] < -0.49


def test_unconstrained_reallocation_retains_dls_and_nullspace_home_preference():
    rng = np.random.default_rng(23)
    jacobian, twist, reference = rng.normal(size=(6, 8)), rng.normal(size=6), rng.normal(size=8)
    inverse = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.05**2 * np.eye(6), np.eye(6))
    expected = inverse @ twist + (np.eye(8) - inverse @ jacobian) @ reference
    actual = saturated_dls(jacobian, twist, reference, np.full(8, -100), np.full(8, 100))
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_batched_device_reallocation_matches_cpu_with_different_active_limits():
    torch = pytest.importorskip("torch")
    from boya_blind_grasp.tensor_math import saturated_dls as device_dls

    rng = np.random.default_rng(12)
    jacobian = rng.normal(size=(4, 6, 8))
    twist, reference = rng.normal(size=(4, 6)), rng.normal(size=(4, 8)) * 0.1
    lower, upper = np.full((4, 8), -0.5), np.full((4, 8), 0.5)
    lower[0, -2:] = 0
    upper[1, -2:] = 0
    lower[2] = 0
    upper[3] = 0
    expected = np.stack(
        [
            saturated_dls(j, t, r, lo, hi)
            for j, t, r, lo, hi in zip(jacobian, twist, reference, lower, upper, strict=True)
        ]
    )
    result = device_dls(*(torch.tensor(x) for x in (jacobian, twist, reference, lower, upper)))
    np.testing.assert_allclose(result.numpy(), expected, atol=2e-12)
    assert np.all(expected >= lower) and np.all(expected <= upper)


@pytest.mark.parametrize("ik_reference", ["command", "command_margin"])
def test_command_reference_does_not_drift_past_reached_goal_when_actual_arm_is_blocked(
    object_bank, ik_reference
):
    import mujoco

    from boya_blind_grasp.task import PaperTaskEnv

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    position = env.data.site_xpos[env.index.palm_site].copy()
    rotation = env.data.site_xmat[env.index.palm_site].reshape(3, 3).copy()
    command = env.palm_command.copy()
    # The servo cannot reach its already-correct command in this hypothetical
    # blocked state. Its measured pose must not make that command drift away.
    env.data.qpos[env.index.palm_qpos[3]] += 0.25
    mujoco.mj_forward(env.model, env.data)
    saved = {name: getattr(env.data, name).copy() for name in ("qpos", "qvel", "ctrl")}
    for _ in range(1000):
        command = env.palm.command(env.data, command, position, rotation, 0.001)
    np.testing.assert_allclose(command, env.palm_command, atol=1e-7)
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(env.data, name), value)


def test_bounded_reference_limits_ur_position_error_without_changing_blocked_state(object_bank):
    from boya_blind_grasp.task import PaperTaskEnv

    object_bank.config["task"]["palm_ik_reference"] = "bounded"
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    qpos = env.data.qpos.copy()
    command = env.palm_command.copy()
    goal = env.reach_position + [0.3, 0.2, -0.2]
    for _ in range(1000):
        following = env.palm.command(env.data, command, goal, env.reach_rotation, 0.001)
        assert np.all(abs(following - command) <= env.palm.speed * 0.001 + 1e-12)
        error = following[:6] - qpos[env.index.palm_qpos[:6]]
        assert np.all(error >= env.palm.arm_tracking_limits[:, 0] - 1e-12)
        assert np.all(error <= env.palm.arm_tracking_limits[:, 1] + 1e-12)
        command = following
    np.testing.assert_array_equal(env.data.qpos, qpos)
