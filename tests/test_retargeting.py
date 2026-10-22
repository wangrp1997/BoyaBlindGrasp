import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("dex_retargeting")
pytest.importorskip("torch")

from boya_blind_grasp.retargeting import (  # noqa: E402
    LINK_NAMES,
    TIP_INDICES,
    BoyaHandGeometry,
    DexBoyaRetargeter,
    derive_hand_urdf,
    kinematics_audit,
)
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS  # noqa: E402


@pytest.fixture
def hand_adapter(tmp_path):
    path = tmp_path / "hand.urdf"
    derive_hand_urdf(path)
    return path, BoyaHandGeometry()


def test_derived_model_contains_only_palm_fingers_and_source_mimic(hand_adapter):
    path, _ = hand_adapter
    root = ET.parse(path).getroot()
    joints = root.findall("joint")
    active = {j.get("name") for j in joints if j.get("type") != "fixed"}
    assert active == set(FINGER_JOINTS) | {child for child, _ in MIMIC_JOINTS}
    assert all(root.find(f"link[@name='{name}']") is not None for name in LINK_NAMES)
    assert root.find(".//mesh") is None
    assert "FAJ" not in path.read_text()


@pytest.mark.parametrize("mode", ["position", "vector", "dexpilot"])
def test_pinocchio_and_mujoco_match_full_finger_range(hand_adapter, mode):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter(mode, path)
    audit = kinematics_audit(adapter, geometry, samples=24)
    assert audit["passed"]
    assert audit["max_landmark_error_m"] < 1e-6
    assert adapter.optimizer.target_joint_names == list(FINGER_JOINTS)
    assert adapter.sequence.filter is None


@pytest.mark.parametrize("mode", ["position", "vector"])
def test_known_reachable_pose_is_recovered_with_strict_bounds(hand_adapter, mode):
    path, geometry = hand_adapter
    target_pose = np.zeros(16)
    target_pose[2:4] = 0.4
    target_pose[[5, 6, 8, 9, 11, 12, 14, 15]] = 0.6
    target = geometry.forward(target_pose)
    adapter = DexBoyaRetargeter(mode, path)
    posture, status = adapter.solve(target)
    assert status["status"] > 0 and not status["budget_exhausted"]
    assert np.all(posture >= geometry.limits[:, 0])
    assert np.all(posture <= geometry.limits[:, 1])
    error = np.linalg.norm(adapter.forward(posture)[TIP_INDICES] - target[TIP_INDICES], axis=1)
    assert np.max(error) < 1e-4


def test_dexpilot_sequence_reset_clears_projection_hysteresis(hand_adapter):
    path, _ = hand_adapter
    adapter = DexBoyaRetargeter("dexpilot", path)
    adapter.optimizer.projected[:] = True
    adapter.last[:] = 0.4
    adapter.reset()
    assert not adapter.optimizer.projected.any()
    np.testing.assert_array_equal(adapter.last, np.zeros(16))


def test_solver_failure_is_not_reported_as_previous_posture(hand_adapter, monkeypatch):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter("position", path)

    class FailedOptimizer:
        def set_min_objective(self, objective):
            pass

        def optimize(self, value):
            raise RuntimeError("deliberate failure")

    monkeypatch.setattr(adapter.optimizer, "opt", FailedOptimizer())
    with pytest.raises(RuntimeError, match="deliberate failure"):
        adapter.solve(geometry.neutral_points)


def test_target_normalization_is_invariant_to_camera_pose_and_units(hand_adapter):
    _, geometry = hand_adapter
    human = geometry.neutral_points.copy()
    angle = 0.7
    rotation = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    expected = geometry.targets(human)
    actual = geometry.targets((human @ rotation.T + [1, 2, 3]) * 1000)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_budget_exhaustion_is_distinct_from_convergence(hand_adapter, monkeypatch):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter("position", path)

    class BudgetOptimizer:
        def set_min_objective(self, objective):
            pass

        def optimize(self, value):
            return np.zeros(16)

        def last_optimize_result(self):
            return 5

        def get_numevals(self):
            return 300

    monkeypatch.setattr(adapter.optimizer, "opt", BudgetOptimizer())
    _, status = adapter.solve(geometry.neutral_points)
    assert status["budget_exhausted"]
    assert not status["converged"]


@pytest.mark.parametrize("method", ["bone", "bone_wrist", "uniform", "uniform_mcp"])
def test_normalization_variants_are_camera_pose_invariant(hand_adapter, method):
    _, geometry = hand_adapter
    human = geometry.neutral_points.copy()
    theta = 0.4
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    expected = geometry.targets(human, normalization=method)
    actual = geometry.targets(human @ rotation.T + [1, 2, 3], normalization=method)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_uniform_scaling_preserves_source_tip_coincidence(hand_adapter):
    _, geometry = hand_adapter
    human = geometry.neutral_points.copy()
    human[4] = human[8]
    uniform = geometry.targets(human, normalization="uniform", scale=1.3)
    anchored = geometry.targets(human, normalization="uniform_mcp", scale=1.3)
    np.testing.assert_allclose(uniform[4], uniform[8], atol=1e-12)
    assert np.linalg.norm(anchored[4] - anchored[8]) > 1e-3


def test_palm_proxy_preserves_all_finger_geometry_and_has_explicit_centroid(hand_adapter):
    _, geometry = hand_adapter
    human = geometry.forward(np.mean(geometry.limits, axis=1)).copy()
    original = geometry.targets(human, normalization="uniform", scale=1.1)
    proxy = geometry.targets(human, normalization="uniform_palm", scale=1.1)
    np.testing.assert_allclose(
        proxy[[5, 9, 13, 17]].mean(axis=0),
        geometry.neutral_points[[5, 9, 13, 17]].mean(axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        proxy[1:, None] - proxy[None, 1:],
        original[1:, None] - original[None, 1:],
        atol=1e-12,
    )
    np.testing.assert_array_equal(proxy[0], np.zeros(3))


def test_diagnostic_scaling_rejects_invalid_or_ambiguous_parameters(hand_adapter):
    _, geometry = hand_adapter
    for scale in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="scale"):
            geometry.targets(geometry.neutral_points, normalization="uniform", scale=scale)
    with pytest.raises(ValueError, match="scale=1"):
        geometry.targets(geometry.neutral_points, normalization="bone", scale=1.2)


@pytest.mark.parametrize("mode", ["position", "vector", "dexpilot"])
def test_free_root_preserves_finger_kinematics_and_mimic(hand_adapter, mode):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter(mode, path, free_root=True)
    posture = np.mean(geometry.limits, axis=1)
    root = np.array([0.02, -0.01, 0.04, 0.13, -0.21, 0.07])
    transform = adapter.palm_transform(root=root)
    expected = geometry.forward(posture) @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(adapter.forward(posture, root=root), expected, atol=2e-7)
    np.testing.assert_array_equal(adapter.limits, geometry.limits)
    qpos = adapter.robot_qpos(posture, root=root)
    for child, parent in MIMIC_JOINTS:
        assert (
            qpos[adapter.robot.get_joint_index(child)]
            == qpos[adapter.robot.get_joint_index(parent)]
        )
    assert len(adapter.last) == 22
    assert adapter.optimizer.norm_delta == 0
    if mode != "position":
        translations = [
            i
            for i, name in enumerate(adapter.optimizer.target_joint_names)
            if "_translation_joint" in name
        ]
        np.testing.assert_array_equal(adapter.parameter_limits[translations], np.zeros((3, 2)))


def test_free_root_position_gradient_matches_finite_difference(hand_adapter):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter("position", path, free_root=True)
    posture = np.mean(geometry.limits, axis=1)
    desired = geometry.forward(posture)
    objective = adapter.optimizer.get_objective_function(
        desired[adapter.optimizer.target_link_human_indices].astype(np.float32),
        np.empty(0),
        adapter.last.copy(),
    )
    parameters = np.zeros(22)
    parameters[adapter.finger_parameters] = posture * 0.7
    parameters[adapter.root_parameters] = [0.012, -0.008, 0.02, 0.04, -0.07, 0.03]
    gradient = np.zeros(22)
    objective(parameters, gradient)
    step = 1e-4
    finite = np.empty(22)
    for i in range(22):
        delta = np.eye(22)[i] * step
        finite[i] = (
            objective(parameters + delta, np.empty(0)) - objective(parameters - delta, np.empty(0))
        ) / (2 * step)
    np.testing.assert_allclose(gradient, finite, rtol=0.01, atol=2e-6)


def test_free_root_solver_recovers_reachable_transformed_landmarks(hand_adapter):
    path, geometry = hand_adapter
    adapter = DexBoyaRetargeter("position", path, free_root=True, function_tolerance=1e-12)
    pose = np.zeros(16)
    pose[[2, 3, 5, 6, 8, 9, 11, 12, 14, 15]] = 0.5
    target = adapter.forward(pose, root=[0.012, -0.015, 0.025, 0.05, -0.1, 0.04])
    posture, status = adapter.solve(target)
    assert status["converged"]
    actual = adapter.forward(posture, root=status["root_parameters"])
    indices = adapter.optimizer.target_link_human_indices
    assert np.max(np.linalg.norm(actual[indices] - target[indices], axis=1)) < 1e-4
    assert np.all(posture >= geometry.limits[:, 0])
    assert np.all(posture <= geometry.limits[:, 1])


def test_mcp_correspondence_motion_depends_on_axis_not_only_link_offset(hand_adapter):
    _, geometry = hand_adapter
    for name, index in zip(("THJ4", "FFJ4", "MFJ4", "RFJ4", "LFJ4"), (1, 5, 9, 13, 17)):
        j = FINGER_JOINTS.index(name)
        low, high = np.zeros(16), np.zeros(16)
        low[j], high[j] = geometry.limits[j]
        span = np.linalg.norm(geometry.forward(high)[index] - geometry.forward(low)[index])
        # THJ3's 31 mm offset lies along THJ4's axis, so its origin stays put.
        # The four finger proximal origins have an offset transverse to J4.
        if name == "THJ4":
            assert span < 1e-10
        else:
            assert span > 0.009
