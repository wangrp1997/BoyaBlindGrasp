import numpy as np
import pytest

from boya_blind_grasp.landmarks import rigid_alignment


def test_rigid_alignment_recovers_planar_palm_and_preserves_distances():
    source = np.array([[-0.03, 0, 0.07], [-0.01, 0, 0.08], [0.01, 0, 0.075], [0.03, 0, 0.06]])
    angle = 0.35
    rotation = np.array(
        [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    )
    target = source @ rotation.T + [0.01, -0.02, 0.04]
    fitted, translation = rigid_alignment(source, target)
    np.testing.assert_allclose(source @ fitted.T + translation, target, atol=1e-12)
    np.testing.assert_allclose(fitted, rotation, atol=1e-12)
    assert np.linalg.det(fitted) == pytest.approx(1)
    with pytest.raises(ValueError, match="collinear"):
        rigid_alignment(np.eye(3)[:, :1] * np.ones((1, 3)), np.zeros((3, 3)))


def test_rigid_alignment_cannot_fit_a_reflection_or_change_scale():
    source = np.vstack((np.zeros(3), np.eye(3)))
    target = source * [-1, 1, 1]
    rotation, translation = rigid_alignment(source, target)
    actual = source @ rotation.T + translation
    assert np.linalg.det(rotation) == pytest.approx(1)
    assert np.linalg.norm(actual - target) > 0.1
    np.testing.assert_allclose(
        np.linalg.norm(actual[:, None] - actual[None], axis=-1),
        np.linalg.norm(source[:, None] - source[None], axis=-1),
        atol=1e-12,
    )
