import numpy as np
import pytest

pytest.importorskip("dex_retargeting")
pytest.importorskip("torch")

from boya_blind_grasp.retargeting import (  # noqa: E402
    BoyaHandGeometry,
    DexBoyaRetargeter,
    derive_hand_urdf,
)
from boya_blind_grasp.retargeting_refinement import (  # noqa: E402
    HandCollisionPenalty,
    RefinedPositionRetargeter,
    RefinedRetargeter,
)

# Known fit-subject proximal/proximal and thumb/distal collision configurations.
# Constants avoid depending on ignored audit arrays or external datasets.
PROXIMAL = np.array(
    [
        1.0472,
        -0.1589089015,
        0.4331623565,
        0.0,
        -0.1405882484,
        0.6783051660,
        0.3184455970,
        -0.2618,
        1.0626853471,
        0.3083760939,
        -0.1024581529,
        1.3050258156,
        0.2037425479,
        0.2618,
        1.4720216540,
        0.0317797388,
    ]
)
THUMB = np.array(
    [
        0.8729500198,
        -0.3655622509,
        0.3118275727,
        0.0,
        0.0156552082,
        1.2405999805,
        0.0,
        0.2618,
        1.4425542541,
        0.0,
        0.1140882242,
        1.5128706696,
        0.0,
        0.2618,
        1.552588794,
        0.0,
    ]
)


def finite_difference(function, point, step=1e-5):
    values = []
    for i in range(len(point)):
        delta = np.eye(len(point))[i] * step
        values.append((function(point + delta) - function(point - delta)) / (2 * step))
    return np.array(values)


@pytest.mark.parametrize("posture", [PROXIMAL, THUMB])
def test_signed_distance_gradient_includes_mimic_and_matches_scalar(posture):
    penalty = HandCollisionPenalty(BoyaHandGeometry())
    value, gradient = penalty.evaluate(posture)
    assert value > 1e-6
    finite = finite_difference(lambda q: penalty.evaluate(q, gradient=False)[0], posture)
    np.testing.assert_allclose(gradient, finite, rtol=1e-4, atol=1e-8)


def test_collision_penalty_is_zero_for_neutral_separated_hand():
    penalty = HandCollisionPenalty(BoyaHandGeometry())
    value, gradient = penalty.evaluate(np.zeros(16))
    assert value == 0
    np.testing.assert_array_equal(gradient, np.zeros(16))


@pytest.mark.parametrize("mode", ["position", "vector", "dexpilot"])
def test_augmented_objective_scalar_and_all_22_gradients_agree(tmp_path, mode):
    path = tmp_path / "hand.urdf"
    derive_hand_urdf(path)
    adapter = RefinedRetargeter(mode, path, collision_weight=25, continuity_weight=1e-4)
    geometry = BoyaHandGeometry()
    objective = adapter.objective(geometry.neutral_points)
    parameters = adapter.last.copy()
    parameters[adapter.finger_parameters] = THUMB
    parameters[adapter.root_parameters] = [0.01, -0.02, 0.03, 0.04, -0.02, 0.03]
    gradient = np.zeros(22)
    objective(parameters, gradient)
    finite = finite_difference(lambda q: objective(q, np.empty(0)), parameters)
    np.testing.assert_allclose(gradient, finite, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("mode", ["position", "vector", "dexpilot"])
def test_zero_weight_wrapper_preserves_original_objective(tmp_path, mode):
    path = tmp_path / "hand.urdf"
    derive_hand_urdf(path)
    base = DexBoyaRetargeter(mode, path, free_root=True, function_tolerance=1e-12)
    refined = RefinedRetargeter(mode, path)
    goals = BoyaHandGeometry().neutral_points
    x = base.last.copy()
    x[base.finger_parameters] = PROXIMAL
    ga, gb = np.zeros(22), np.zeros(22)
    assert base.objective(goals)(x, ga) == refined.objective(goals)(x, gb)
    np.testing.assert_array_equal(ga, gb)
    if mode == "position":
        previous = RefinedPositionRetargeter(path)
        gc = np.zeros(22)
        assert previous.objective(goals)(x, gc) == refined.objective(goals)(x, gb)
        np.testing.assert_array_equal(gc, gb)
    with pytest.raises(ValueError, match="nonnegative"):
        RefinedPositionRetargeter(path, collision_weight=-1)
