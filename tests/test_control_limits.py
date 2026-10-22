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
