"""Compare three upstream modes on identical real DexYCB frames; no training."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.retargeting import (
    FIT_INDICES,
    MODES,
    TIP_INDICES,
    BoyaHandGeometry,
    DexBoyaRetargeter,
    dependency_versions,
    derive_hand_urdf,
    kinematics_audit,
    sample_dexycb,
)
from boya_blind_grasp.robot import FINGER_JOINTS


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def pose_metrics(geometry, posture, target, human):
    points = geometry.forward(posture)
    penetration, pair = geometry.self_penetration()
    errors = np.linalg.norm(points - target, axis=1)
    tip_gap = np.linalg.norm(points[TIP_INDICES[1:]] - points[4], axis=1)
    target_gap = np.linalg.norm(target[TIP_INDICES[1:]] - target[4], axis=1)
    human_gap = np.linalg.norm(human[TIP_INDICES[1:]] - human[4], axis=1)
    robot_width = np.linalg.norm(geometry.neutral_points[17] - geometry.neutral_points[5])
    human_width = np.linalg.norm(human[17] - human[5])
    directions, expected = [], []
    for start in (1, 5, 9, 13, 17):
        directions.extend(np.diff(points[start : start + 4], axis=0))
        expected.extend(np.diff(target[start : start + 4], axis=0))
    directions, expected = np.array(directions), np.array(expected)
    cosine = np.sum(directions * expected, axis=1)
    cosine /= np.linalg.norm(directions, axis=1) * np.linalg.norm(expected, axis=1)
    near = np.minimum(posture - geometry.limits[:, 0], geometry.limits[:, 1] - posture)
    return {
        "tip_errors_m": errors[TIP_INDICES].tolist(),
        "tip_rmse_m": float(np.sqrt(np.mean(errors[TIP_INDICES] ** 2))),
        "landmark_rmse_m": float(np.sqrt(np.mean(errors[FIT_INDICES] ** 2))),
        "bone_angle_mean_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).mean()),
        "pinch_gap_error_m": np.abs(tip_gap - target_gap).tolist(),
        "source_aperture_normalized_error": np.abs(
            tip_gap / robot_width - human_gap / human_width
        ).tolist(),
        "self_penetration_m": penetration,
        "worst_self_pair": pair,
        "near_limit_fraction": float(np.mean(near < 1e-4)),
    }


def summarize(rows):
    good = [r for r in rows if r.get("failure") is None]
    scalar = (
        "tip_rmse_m",
        "landmark_rmse_m",
        "bone_angle_mean_deg",
        "self_penetration_m",
        "near_limit_fraction",
        "sample_step_per_source_frame_rad",
    )
    result = {
        "frames": len(rows),
        "solved": len(good),
        "failed": len(rows) - len(good),
        "budget_exhausted": sum(r.get("budget_exhausted", False) for r in good),
        "converged": sum(r.get("converged", False) for r in good),
    }
    result.update({key: distribution([r[key] for r in good if key in r]) for key in scalar})
    for key in ("tip_errors_m", "pinch_gap_error_m", "source_aperture_normalized_error"):
        result[key] = distribution([v for r in good for v in r[key]])
    result["self_penetration_counts"] = {
        str(t): sum(r["self_penetration_m"] > t for r in good) for t in (0, 0.0005, 0.001, 0.002)
    }
    return result


def pca_diagnostics(postures, records, geometry, eligible):
    train = [
        i
        for i, r in enumerate(records)
        if r["split"] == "fit" and eligible[i] and np.isfinite(postures[i]).all()
    ]
    held = [
        i
        for i, r in enumerate(records)
        if r["split"] != "fit" and eligible[i] and np.isfinite(postures[i]).all()
    ]
    if len(train) < 17 or not held:
        return {"skipped": "Insufficient successful fit/held-out samples"}
    result = {
        "fit_subjects": [7, 8],
        "held_out_subjects": [9, 10],
        "fit_frames": len(train),
        "held_out_frames": len(held),
        "approved_for_training": False,
        "collision_filter_applied": False,
        "raw_proposals": "held-out retargeted postures; not sampled PPO actions",
        "ranks": {},
    }
    for rank in (3, 6, 9, 12):
        prior = PosturePrior.fit(postures[train], rank, beta=0.5)
        reconstructions = (postures[held] - prior.mean) @ prior.basis.T @ prior.basis + prior.mean
        mixed = 0.5 * postures[held] + 0.5 * reconstructions
        violations = np.maximum(geometry.limits[:, 0] - mixed, mixed - geometry.limits[:, 1])
        # Match task.py / warp_task.py: Eq. 1 blend, then finger-limit clipping.
        clipped = np.clip(mixed, geometry.limits[:, 0], geometry.limits[:, 1])
        penetration = []
        for posture in clipped:
            geometry.forward(posture)
            penetration.append(geometry.self_penetration()[0])
        result["ranks"][str(rank)] = {
            "held_out_reconstruction_rmse_rad": float(
                np.sqrt(np.mean((reconstructions - postures[held]) ** 2))
            ),
            "beta_05_preclip_limit_violation_frames": int(
                np.sum(np.max(violations, axis=1) > 1e-8)
            ),
            "beta_05_preclip_max_limit_violation_rad": float(max(0, violations.max())),
            "beta_05_after_clip_self_penetration_m": distribution(penetration),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/dexycb/extracted"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-per-subject", type=int, default=5)
    parser.add_argument("--frames-per-clip", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    urdf = args.output.parent / "boya_palm_kinematics.urdf"
    provenance = derive_hand_urdf(urdf)
    geometry = BoyaHandGeometry()
    adapters = {mode: DexBoyaRetargeter(mode, urdf) for mode in MODES}
    audits = {
        mode: kinematics_audit(adapter, geometry, seed=args.seed)
        for mode, adapter in adapters.items()
    }
    if not all(audit["passed"] for audit in audits.values()):
        raise RuntimeError(f"Kinematics audit failed: {audits}")
    records, human, selection = sample_dexycb(
        args.data_root,
        clips_per_subject=args.clips_per_subject,
        frames_per_clip=args.frames_per_clip,
        seed=args.seed,
    )
    targets = np.array([geometry.targets(value) for value in human])
    postures = np.full((3, len(records), 16), np.nan)
    report = {
        "kind": "real DexYCB three-mode kinematic pilot; not physical grasping",
        "complete_official_dataset": False,
        "trained_policy": False,
        "approved_prior": False,
        "dependencies": dependency_versions(),
        "derived_model": provenance,
        "kinematics": audits,
        "sampling": selection,
        "joint_names": list(FINGER_JOINTS),
        "frames": len(records),
        "preprocessing": (
            "anatomical palm alignment; neutral-MCP anchoring; per-bone length normalization"
        ),
        "preprocessing_limitation": (
            "bone normalization can change human pinch/contact relationships"
        ),
        "optimizer": {
            "normal_delta": 0,
            "low_pass_filter": False,
            "max_evaluations": 300,
            "ftol_abs": 1e-10,
            "ftol_rel": 1e-8,
            "xtol_rel": 1e-6,
            "joint_limit_slack_rad": 0,
            "sequence_reset": "q and DexPilot hysteresis",
            "vector_landmarks": "all fingertip pairs and palm-to-tip; same as DexPilot",
            "mode_specific_loss": "upstream defaults; never compare native losses across modes",
        },
        "thresholds": {
            "kinematics_m": 1e-4,
            "penetration_m": [0, 0.0005, 0.001, 0.002],
            "pose_quality_pass_threshold": None,
        },
        "modes": {},
        "neutral_baseline": [],
    }
    for target, source in zip(targets, human, strict=True):
        report["neutral_baseline"].append(pose_metrics(geometry, geometry.neutral, target, source))
    for mode_number, (mode, adapter) in enumerate(adapters.items()):
        rows, last_clip, previous, previous_frame = [], None, None, None
        start = time.perf_counter()
        for i, (record, target, source) in enumerate(zip(records, targets, human, strict=True)):
            if record["clip"] != last_clip:
                adapter.reset()
                previous = previous_frame = None
                last_clip = record["clip"]
            row = {**record, "failure": None}
            try:
                posture, status = adapter.solve(target)
                postures[mode_number, i] = posture
                row.update(status)
                row.update(pose_metrics(geometry, posture, target, source))
                if previous is not None:
                    row["sample_step_per_source_frame_rad"] = float(
                        np.max(np.abs(posture - previous)) / (record["frame"] - previous_frame)
                    )
                previous, previous_frame = posture, record["frame"]
            except (RuntimeError, ValueError) as exc:
                row["failure"] = f"{type(exc).__name__}: {exc}"
                adapter.reset()
                previous = previous_frame = None
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"{mode}: {i + 1}/{len(records)}", flush=True)
        report["modes"][mode] = {
            "summary": summarize(rows),
            "rows": rows,
            "wall_seconds": time.perf_counter() - start,
            "by_split": {
                split: summarize([r for r in rows if r["split"] == split])
                for split in ("fit", "validation", "test")
            },
            "pca_diagnostics": pca_diagnostics(
                postures[mode_number], records, geometry, [r.get("converged", False) for r in rows]
            ),
        }
    report["neutral_baseline_summary"] = summarize(report.pop("neutral_baseline"))
    artifact = args.output.with_suffix(".npz")
    np.savez_compressed(
        artifact,
        human=human,
        targets=targets,
        postures=postures,
        modes=np.array(MODES),
        records=json.dumps(records),
    )
    report["arrays"] = artifact.name
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({mode: value["summary"] for mode, value in report["modes"].items()}, indent=2))


if __name__ == "__main__":
    main()
