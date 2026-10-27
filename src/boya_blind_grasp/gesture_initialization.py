"""Opt-in teacher initialization from a named Boya pose, beyond the paper PCA.

Only the initial finger distribution means change. Targets still pass through
the original decoder, PCA, engage gate and persistent command slew. All finger
outputs remain independently trainable; score, critic and exploration are kept.
"""

import json
from pathlib import Path

import numpy as np

from .datasets import sha256
from .robot import FINGER_JOINTS, repository_root


def fit_decoder_target(desired, limits, prior, margin):
    """Bounded least squares through Eq. 1, without a SciPy runtime dependency.

The affine PCA blend has eigenvalues 1 and 1-beta. Projected gradient descent
finds a decoder target inside its bounds; unattainable templates retain an
explicit residual. This never adjusts the PCA or a measured simulation state.
"""
    desired, limits = np.asarray(desired, dtype=float), np.asarray(limits, dtype=float)
    if (desired.shape != (16,) or limits.shape != (16, 2)
            or not np.isfinite(desired).all() or not np.isfinite(limits).all()
            or not np.isfinite(margin) or margin <= 0
            or np.any(limits[:, 1] - limits[:, 0] <= 2 * margin)
            or np.any(desired < limits[:, 0]) or np.any(desired > limits[:, 1])):
        raise ValueError(
            "Template requires 16 finite in-range angles and a positive decoder margin"
        )
    matrix, offset = np.eye(16), np.zeros(16)
    if prior is not None:
        if prior.beta >= 1:
            raise ValueError("Template compensation requires PCA beta < 1")
        projection = prior.basis.T @ prior.basis
        matrix = (1 - prior.beta) * matrix + prior.beta * projection
        offset = prior.beta * (prior.mean - projection @ prior.mean)
    lower, upper = limits[:, 0] + margin, limits[:, 1] - margin
    target = np.clip(desired, lower, upper)
    step = 1 / np.linalg.norm(matrix, ord=2) ** 2
    for _ in range(2048):
        following = np.clip(
            target - step * matrix.T @ (matrix @ target + offset - desired), lower, upper
        )
        if np.max(np.abs(following - target)) < 1e-10:
            target = following
            break
        target = following
    else:
        raise ValueError("Template compensation did not converge within its fixed budget")
    return target


def initialize_teacher_fingers(teacher, limits, config, prior):
    """Initialize new teachers only; loaded state_dicts need no template at inference."""
    settings = config.get("teacher_initialization", {})
    mode = settings.get("mode", "random_v1")
    if mode == "random_v1":
        return {"mode": mode}
    if mode != "canondex_wrap_v1":
        raise ValueError(f"Unknown teacher initialization: {mode}")
    path = Path(settings["template"])
    if not path.is_absolute():
        path = repository_root() / path
    template = json.loads(path.read_text())
    if (template.get("schema_version") != 1
            or template.get("id") != "canondex_five_finger_wrap_v1"
            or template.get("joint_names") != list(FINGER_JOINTS)
            or not template.get("source", {}).get("sha256")):
        raise ValueError("Template lacks named Boya finger coordinates or source provenance")
    limits = limits.detach().cpu().numpy() if hasattr(limits, "detach") else limits
    limits = np.asarray(limits, dtype=float)
    template_angles = np.asarray(template["targets_rad"], dtype=float)
    fraction = settings["closure_fraction"]
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Template closure fraction must be in (0,1]")
    opening = np.array([config["pregrasp"][name] for name in FINGER_JOINTS], dtype=float)
    desired = opening + fraction * (template_angles - opening)
    margin = settings["joint_margin_rad"]
    target = fit_decoder_target(desired, limits, prior, margin)
    normalized = 2 * (target - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1
    logits = np.arctanh(normalized)
    import torch

    head = teacher.actor[-1]
    with torch.no_grad():
        head.weight[:16].zero_()
        head.bias[:16].copy_(torch.as_tensor(logits, device=head.bias.device,
                                            dtype=head.bias.dtype))
    effective = np.clip(prior.project(target) if prior is not None else target, *limits.T)
    return {
        "mode": mode,
        "template_sha256": sha256(path),
        "source": template["source"],
        "joint_names": list(FINGER_JOINTS),
        "source_template_angles_rad": template_angles.tolist(),
        "closure_fraction": fraction,
        "desired_angles_rad": desired.tolist(),
        "decoder_target_rad": target.tolist(),
        "initial_mean_after_pca_and_clip_rad": effective.tolist(),
        "template_max_error_rad": float(np.max(np.abs(effective - desired))),
        "template_rmse_rad": float(np.sqrt(np.mean((effective - desired) ** 2))),
        "decoder_margin_rad": margin,
        "scope": "initial finger mean only; independent trainable outputs and original score",
        "learning_speedup_verified": False,
    }
