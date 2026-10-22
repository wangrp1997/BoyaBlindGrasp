import json

import numpy as np
import pytest

from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.prior import (
    DEXYCB_FINGERS,
    BoyaRetargeter,
    hand_frame,
    load_dexycb_joints,
)


def test_human_palm_coordinates_are_rigid_motion_and_unit_invariant():
    joints = np.zeros((21, 3))
    for i, indices in enumerate(DEXYCB_FINGERS.values()):
        for segment, joint in enumerate(indices):
            joints[joint] = [-0.04 + i * 0.02, segment**2 * 0.005, 0.05 + segment * 0.025]
    theta = 0.7
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    expected = hand_frame(joints)
    actual = hand_frame((joints @ rotation.T + [2, 3, 4]) * 1000) / 1000
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_boya_retargeter_uses_mimic_chain_rule_and_improves_cartesian_fit():
    retargeter = BoyaRetargeter()
    pose = retargeter.neutral.copy()
    pose[[2, 3, 5, 6, 8, 9, 11, 12, 14, 15]] = 0.55
    positions, jacobian = retargeter.forward(pose, jacobian=True)
    epsilon = 1e-6
    for column in (2, 6, 9, 12, 15):
        perturbed = pose.copy()
        perturbed[column] += epsilon
        moved, _ = retargeter.forward(perturbed)
        np.testing.assert_allclose(
            (moved - positions).ravel() / epsilon, jacobian[:, column], atol=2e-6
        )
    joints = np.zeros((21, 3))
    for i, indices in enumerate(DEXYCB_FINGERS.values()):
        joints[indices[0]] = retargeter.mcp[i]
        joints[list(indices[1:])] = positions[i * 3 : i * 3 + 3]
    posture, error = retargeter.solve(joints)
    assert error["final_rms_m"] < error["initial_rms_m"] * 0.7
    assert np.all(posture >= retargeter.index.finger_limits[:, 0])
    assert np.all(posture <= retargeter.index.finger_limits[:, 1])


def test_pca_loader_rejects_another_hand_or_unaudited_basis(tmp_path):
    artifact = tmp_path / "fake_prior.npz"
    np.savez(
        artifact,
        mean=np.zeros(16),
        basis=np.eye(16)[:3],
        metadata=json.dumps({"hand": "MANO", "source_dataset": "DexYCB"}),
    )
    with pytest.raises(ValueError, match="provenance"):
        PosturePrior.load(artifact)


def test_dexycb_loader_rejects_full_and_partial_finite_missing_annotations(tmp_path):
    label = tmp_path / "labels.npz"
    joints = np.arange(63, dtype=float).reshape(1, 21, 3) / 100
    np.savez(label, joint_3d=joints)
    np.testing.assert_array_equal(load_dexycb_joints(label), joints[0])
    for missing in ([8], list(range(21))):
        incomplete = joints.copy()
        incomplete[0, missing] = -1
        assert np.isfinite(incomplete).all()
        np.savez(label, joint_3d=incomplete)
        with pytest.raises(ValueError, match="Missing DexYCB"):
            load_dexycb_joints(label)
