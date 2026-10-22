"""Controlled target-generation audit; no changes to default policy or prior.

Primary 2x2 contrasts separate bone replacement from MCP anchoring at scale=1.
Uniform-scale sweeps retain each anchoring convention. Common shape metrics use
the unmodified source hand; target-fit losses across configurations are not a
common accuracy measure. Subject 10 stays untouched by this diagnostic.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit
from boya_blind_grasp.prior import DEXYCB_FINGERS, hand_frame
from boya_blind_grasp.retargeting import (
    TIP_INDICES,
    BoyaHandGeometry,
    DexBoyaRetargeter,
)
from boya_blind_grasp.robot import repository_root


def summary(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def source_metrics(geometry, posture, human, goals):
    points = geometry.forward(posture)
    local = hand_frame(human) @ geometry.anatomical_basis.T
    robot_width = np.linalg.norm(geometry.neutral_points[17] - geometry.neutral_points[5])
    human_width = np.linalg.norm(local[17] - local[5])
    robot_gaps = np.linalg.norm(points[TIP_INDICES[1:]] - points[4], axis=1) / robot_width
    human_gaps = np.linalg.norm(local[TIP_INDICES[1:]] - local[4], axis=1) / human_width
    dot = []
    for indices in DEXYCB_FINGERS.values():
        a, b = [np.diff(value[list(indices)], axis=0) for value in (points, local)]
        dot.extend(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    penetration, pair = geometry.self_penetration()
    return {
        "source_aperture_mae": float(np.mean(np.abs(robot_gaps - human_gaps))),
        "source_aperture_bias": float(np.mean(robot_gaps - human_gaps)),
        "source_bone_angle_deg": float(np.rad2deg(np.arccos(np.clip(dot, -1, 1))).mean()),
        "target_tip_rmse_m": float(
            np.sqrt(np.mean(np.sum((points[TIP_INDICES] - goals[TIP_INDICES]) ** 2, axis=1)))
        ),
        "mean_flexion_rad": float(np.mean(posture[[2, 3, 5, 6, 8, 9, 11, 12, 14, 15]])),
        "self_penetration_m": penetration,
        "pair": pair,
    }


def summarize(rows):
    good = [row for row in rows if not row.get("failure")]
    result = {
        "frames": len(rows),
        "returned": len(good),
        "converged": sum(row["converged"] for row in good),
        "over_2mm": sum(row["self_penetration_m"] > 0.002 for row in good),
    }
    for key in (
        "source_aperture_mae",
        "source_aperture_bias",
        "source_bone_angle_deg",
        "target_tip_rmse_m",
        "mean_flexion_rad",
        "self_penetration_m",
    ):
        result[key] = summary([row[key] for row in good])
    checked = [row["triangle_check"] for row in good if row.get("triangle_check") is not None]
    result["worst_pair_surface_checks"] = {
        "checked_frames": len(checked),
        "intersecting": sum(check["triangle_surface_intersection"] for check in checked),
        "no_surface_intersection": sum(
            not check["triangle_surface_intersection"] for check in checked
        ),
        "negative_query_is_not_proof_of_no_solid_overlap": True,
    }
    return result


def paired_contrasts(rows):
    contrasts = {}
    for label, first, second in (
        ("bone_replacement_at_fixed_mcp", "uniform_mcp_1.00", "bone_1.00"),
        ("bone_replacement_at_source_mcp", "uniform_1.00", "bone_wrist_1.00"),
        ("mcp_anchoring_with_bone_replacement", "bone_wrist_1.00", "bone_1.00"),
        ("mcp_anchoring_with_uniform_scale", "uniform_1.00", "uniform_mcp_1.00"),
    ):
        a, b = rows[first], rows[second]
        pairs = [
            (x, y) for x, y in zip(a, b, strict=True) if x.get("converged") and y.get("converged")
        ]
        by_split = {}
        for split in ("fit", "validation"):
            selected = [(x, y) for x, y in pairs if x["split"] == split]
            by_split[split] = {"paired_frames": len(selected)}
            for key in ("source_aperture_mae", "source_bone_angle_deg", "self_penetration_m"):
                by_split[split][key + "_second_minus_first"] = summary(
                    [y[key] - x[key] for x, y in selected]
                )
            by_split[split]["over_2mm_count_second_minus_first"] = sum(
                int(y["self_penetration_m"] > 0.002) - int(x["self_penetration_m"] > 0.002)
                for x, y in selected
            )
        contrasts[label] = {"first": first, "second": second, "by_split": by_split}
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/comparison.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = np.load(args.input, allow_pickle=False)
    records = json.loads(str(arrays["records"]))
    selected = [i for i, row in enumerate(records) if row["split"] in ("fit", "validation")]
    geometry = BoyaHandGeometry()
    # Regression: adding diagnostic variants must leave the original 500 targets unchanged.
    assert np.array_equal(
        np.array([geometry.targets(h) for h in arrays["human"]]), arrays["targets"]
    )
    adapter = DexBoyaRetargeter("position", args.input.parent / "boya_palm_kinematics.urdf")
    checker = TriangleSurfaceAudit(geometry.model, geometry.data)
    configurations = [("bone", 1.0), ("bone_wrist", 1.0)] + [
        (method, scale)
        for method in ("uniform", "uniform_mcp")
        for scale in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
    ]
    rows, variants = {}, {}
    saved_postures = np.full((len(configurations), len(selected), 16), np.nan)
    for number, (method, scale) in enumerate(configurations):
        name = f"{method}_{scale:.2f}"
        values, last_clip = [], None
        for offset, index in enumerate(selected):
            record = records[index]
            if last_clip != record["clip"]:
                adapter.reset()
                last_clip = record["clip"]
            row = {**record, "failure": None}
            try:
                goals = geometry.targets(arrays["human"][index], normalization=method, scale=scale)
                posture, status = adapter.solve(goals)
                saved_postures[number, offset] = posture
                row.update(status)
                row.update(source_metrics(geometry, posture, arrays["human"][index], goals))
                row["triangle_check"] = checker.worst_hand_pair(set(geometry.index.contact_bodies))
            except (RuntimeError, ValueError) as exc:
                row["failure"] = str(exc)
                adapter.reset()
            values.append(row)
        rows[name] = values
        variants[name] = {
            "normalization": method,
            "scale": scale,
            "by_split": {
                split: summarize([row for row in values if row["split"] == split])
                for split in ("fit", "validation")
            },
        }
        print(
            name,
            {
                split: {key: result[key] for key in ("frames", "converged", "over_2mm")}
                for split, result in variants[name]["by_split"].items()
            },
            flush=True,
        )
    result = {
        "kind": "controlled Boya retargeting adaptation diagnosis",
        "source_sha256": {
            str(path.relative_to(repository_root())): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__).resolve(),
                repository_root() / "src/boya_blind_grasp/retargeting.py",
                repository_root() / "src/boya_blind_grasp/mesh_audit.py",
            ]
        },
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "protocol": {
            "mode": "position",
            "frames": len(selected),
            "split_counts": dict(Counter(records[i]["split"] for i in selected)),
            "test_subject_10_used": False,
            "default_targets_unchanged": True,
            "scale_grid_prespecified": [0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
            "common_metrics": "aperture/palm-width and bone directions vs unchanged source",
            "aperture_bias": "positive = more open than source after palm-width normalization",
            "target_fit_errors_comparable_across_variants": False,
            "triangle_check": "deepest hull-contact pair per frame above 2mm only",
            "triangle_depth_reported": False,
            "runtime_robot_modified": False,
            "prior_exported": False,
            "training_started": False,
        },
        "variants": variants,
        "paired_contrasts": paired_contrasts(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        postures=saved_postures,
        original_indices=np.array(selected),
        variants=np.array(list(variants)),
    )


if __name__ == "__main__":
    main()
