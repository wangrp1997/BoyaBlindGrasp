"""Compare minimal offline losses, with unchanged targets, limits and mimic.

Weights are fixed before this comparison: continuity 1e-4 mean rad^2; collision
25/m times summed signed-distance^2 (same inverse-length scale as Huber beta).
Fit/validation are separate; subject 10 is not part of this selection run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_landmark_alignment import metrics

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit
from boya_blind_grasp.retargeting import BoyaHandGeometry
from boya_blind_grasp.retargeting_refinement import RefinedPositionRetargeter

VARIANTS = {
    "position": {"collision_weight": 0.0, "continuity_weight": 0.0},
    "continuity": {"collision_weight": 0.0, "continuity_weight": 1e-4},
    "collision": {"collision_weight": 25.0, "continuity_weight": 0.0},
}


def summary(rows):
    good = [r for r in rows if r.get("converged")]
    out = {
        "frames": len(rows),
        "converged": len(good),
        "budget_exhausted": sum(r.get("budget_exhausted", False) for r in rows),
        "failures": sum(r.get("failure") is not None for r in rows),
        "over_2mm": sum(r["self_penetration_m"] > 0.002 for r in good),
    }
    for key in (
        "self_penetration_m",
        "fit_point_rmse_m",
        "source_aperture_mae",
        "source_aperture_bias",
        "source_bone_angle_deg",
        "mean_flexion_rad",
        "mcp_rmse_m",
        "evaluations",
    ):
        values = [r[key] for r in good]
        out[key] = (
            {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(np.max(values)),
            }
            if values
            else None
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/comparison.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = np.load(args.input, allow_pickle=False)
    records = json.loads(str(source["records"]))
    selected = np.array([i for i, r in enumerate(records) if r["split"] in ("fit", "validation")])
    geometry = BoyaHandGeometry()
    checker = TriangleSurfaceAudit(geometry.model, geometry.data)
    saved = np.full((len(VARIANTS), len(selected), 16), np.nan)
    transforms = np.full((len(VARIANTS), len(selected), 4, 4), np.nan)
    rows, summaries = {}, {}
    for number, (name, weights) in enumerate(VARIANTS.items()):
        adapter = RefinedPositionRetargeter(
            args.input.parent / "landmark_audit_hand.urdf", **weights
        )
        values, previous_clip, previous_pose = [], None, None
        for j, i in enumerate(selected):
            record = records[i]
            if previous_clip != record["clip"]:
                adapter.reset()
                previous_clip, previous_pose = record["clip"], None
            raw = geometry.targets(source["human"][i], normalization="uniform", scale=1.0)
            row = {**record, "original_index": int(i), "failure": None}
            try:
                posture, status = adapter.solve(raw)
                root = adapter.palm_transform(root=status["root_parameters"])
                local = (raw - root[:3, 3]) @ root[:3, :3]
                row.update(status)
                row.update(metrics(geometry, posture, local))
                row["triangle_check"] = checker.worst_hand_pair(set(geometry.index.contact_bodies))
                row["pose_change_rad"] = (
                    float(np.sqrt(np.mean((posture - previous_pose) ** 2)))
                    if previous_pose is not None
                    else None
                )
                row["objective"] = float(adapter.optimizer.opt.last_optimum_value())
                saved[number, j], transforms[number, j] = posture, root
                previous_pose = posture
            except (ValueError, RuntimeError) as exc:
                row["failure"] = str(exc)
                adapter.reset()
                previous_pose = None
            values.append(row)
        rows[name] = values
        summaries[name] = {
            split: summary([r for r in values if r["split"] == split])
            for split in ("fit", "validation")
        }
        print(
            name,
            {
                s: {
                    k: v[k]
                    for k in ("frames", "converged", "over_2mm", "budget_exhausted", "failures")
                }
                for s, v in summaries[name].items()
            },
            flush=True,
        )
    result = {
        "kind": "free-root offline Position objective ablations",
        "date": "2026-10-22",
        "protocol": {
            "scale": 1.0,
            "variants": VARIANTS,
            "fit_subjects": [7, 8],
            "validation_subjects": [9],
            "test_subject_10_used": False,
            "frames_per_clip": 25,
            "ftol_abs": 1e-12,
            "max_evaluations": 300,
            "robot_mimic_limits_unchanged": True,
            "physical_rollout": False,
            "author_retargeting_objective": False,
        },
        "input_sha256": sha256(args.input),
        "source_sha256": {
            str(p): sha256(p)
            for p in (
                Path(__file__),
                Path("src/boya_blind_grasp/retargeting.py"),
                Path("src/boya_blind_grasp/retargeting_refinement.py"),
            )
        },
        "summaries": summaries,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        postures=saved,
        root_transforms=transforms,
        original_indices=selected,
        variants=np.array(list(VARIANTS)),
    )


if __name__ == "__main__":
    main()
