import numpy as np
import pytest

from boya_blind_grasp.control import GraspFSM, Phase, VelocityTarget
from boya_blind_grasp.observations import JointHistory, PosturePrior
from boya_blind_grasp.robot import merge_hand_command


def test_contact_does_not_reset_integrated_command():
    servo = VelocityTarget(np.zeros(1), max_speed=1.0, slowdown_distance=0.1)
    actual = np.zeros(1)  # Finger blocked by object for the entire interval.
    for _ in range(30):
        servo.step(np.ones(1), 0.004)
    assert servo.q[0] == pytest.approx(0.116)
    assert (actual - servo.q)[0] < -0.1
    assert servo.velocity[0] == 1.0


def test_history_chronology_and_post_limiter_error():
    history = JointHistory(joints=1, frames=2)
    history.reset(np.array([0.0]), np.array([0.1]))
    history.append(np.array([0.2]), np.array([0.4]))
    np.testing.assert_allclose(history.observation(), [0, 0.2, -0.1, -0.2])
    # New network targets are deliberately absent from the observation API.


def test_score_hysteresis_and_regrasp():
    fsm = GraspFSM()
    assert fsm.update(0.8) == Phase.LIFT
    assert fsm.update(0.5) == Phase.LIFT
    assert fsm.update(0.1) == Phase.REACH
    assert fsm.update(0.5) == Phase.REACH
    with pytest.raises(ValueError):
        fsm.update(float("nan"))


def test_pca_preserves_out_of_manifold_residual_when_blended():
    basis = np.eye(16)[:2]
    prior = PosturePrior(np.zeros(16), basis, beta=0.5)
    target = np.ones(16)
    np.testing.assert_allclose(prior.project(target), [1, 1] + [0.5] * 14)


def test_hardware_merge_preserves_ros_wrist_order_and_omits_mimics():
    merged = merge_hand_command([0.1, 0.2], np.arange(16))
    np.testing.assert_array_equal(merged[:2], [0.1, 0.2])
    assert merged.shape == (18,)
    with pytest.raises(ValueError):
        merge_hand_command([0.1], np.arange(16))
