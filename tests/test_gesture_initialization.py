import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from boya_blind_grasp.gesture_initialization import (  # noqa: E402
    fit_decoder_target,
    initialize_teacher_fingers,
)
from boya_blind_grasp.networks import Teacher, decode_action  # noqa: E402
from boya_blind_grasp.observations import PosturePrior  # noqa: E402
from boya_blind_grasp.task import load_config  # noqa: E402


def test_wrap_initializes_only_finger_means_and_can_learn():
    config = load_config("configs/canondex_wrap_initialization_candidate.toml")
    from boya_blind_grasp.env import BlindGraspEnv

    limits = BlindGraspEnv().index.finger_limits
    teacher = Teacher(21)
    reference = copy.deepcopy(teacher)
    # A nontrivial, reproducible PCA; does not need local training artifacts.
    basis = np.linalg.qr(np.random.default_rng(3).normal(size=(16, 6)))[0].T
    prior = PosturePrior(limits.mean(axis=1), basis)
    result = initialize_teacher_fingers(teacher, limits, config, prior)
    for key, value in teacher.state_dict().items():
        if key not in ("actor.6.weight", "actor.6.bias"):
            torch.testing.assert_close(value, reference.state_dict()[key], rtol=0, atol=0)
    torch.testing.assert_close(teacher.actor[-1].weight[16], reference.actor[-1].weight[16])
    torch.testing.assert_close(teacher.actor[-1].bias[16], reference.actor[-1].bias[16])
    actor, critic = torch.randn(3, 1, 40), torch.randn(3, 1, 46)
    raw, _, _, _ = teacher(actor, critic)
    decoded = decode_action(raw, limits)[0, 0, :16]
    np.testing.assert_allclose(decoded.detach(), result["decoder_target_rad"], atol=2e-7)
    decoded.sum().backward()
    assert (teacher.actor[-1].bias.grad[:16].abs() > 0).all()
    assert torch.isfinite(teacher.actor[-1].weight.grad).all()
    assert result["learning_speedup_verified"] is False
    # Runtime inference needs only weights, not the CanonDex checkout or JSON.
    loaded = Teacher(21)
    loaded.load_state_dict(teacher.state_dict())
    torch.testing.assert_close(loaded(actor, critic)[0], raw)


def test_missing_initialization_is_bit_identical_and_unknown_mode_rejected():
    teacher = Teacher(21)
    before = copy.deepcopy(teacher.state_dict())
    assert initialize_teacher_fingers(teacher, None, {}, None) == {"mode": "random_v1"}
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Unknown"):
        initialize_teacher_fingers(teacher, None, {"teacher_initialization": {"mode": "bad"}}, None)


def test_bounded_compensation_matches_feasible_template_and_reports_unreachable_residual():
    limits = np.array([[-1.0, 1.0]] * 16)
    basis = np.eye(16)[:6]
    prior = PosturePrior(np.full(16, 0.2), basis, beta=0.5)
    desired = np.full(16, 0.3)
    target = fit_decoder_target(desired, limits, prior, 0.01)
    np.testing.assert_allclose(prior.project(target), desired, atol=1e-8)
    impossible = np.full(16, -0.9)
    bounded = fit_decoder_target(impossible, limits, prior, 0.01)
    assert np.all((bounded >= -0.99) & (bounded <= 0.99))
    assert np.max(abs(prior.project(bounded) - impossible)) > 0.1
    assert (np.linalg.norm(prior.project(bounded) - impossible)
            < np.linalg.norm(prior.project(impossible) - impossible))
    with pytest.raises(ValueError, match="margin"):
        fit_decoder_target(desired, limits, prior, 0)
