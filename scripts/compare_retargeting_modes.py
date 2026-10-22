"""Compare all three modes with identical collision sweeps on frozen DexYCB frames.

Fit-only selection is frozen before validation solves. Native objective weights
and DexPilot projection semantics are retained, so all weights and common pose
metrics are reported rather than comparing unlike scalar objective values.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from audit_landmark_alignment import metrics
from compare_retargeting_refinements import summary

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.landmarks import rigid_alignment
from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.retargeting import (
    FIT_INDICES,
    MODES,
    TIP_INDICES,
    BoyaHandGeometry,
    dependency_versions,
    derive_hand_urdf,
)
from boya_blind_grasp.retargeting_refinement import RefinedRetargeter

WEIGHTS = (0.0, 25.0, 250.0, 2500.0)
PAIRS = np.array(list(itertools.combinations([0, *TIP_INDICES], 2)))
EXTRA_METRICS = (
    "registered_point_rmse_m",
    "tip_vector_rmse_m",
    "near_limit_fraction",
    "sample_change_per_source_frame_rad",
    "wall_seconds",
)


def distribution(values):
    return (
        {
            "mean": float(np.mean(values)),
            "p95": float(np.quantile(values, 0.95)),
            "max": float(np.max(values)),
        }
        if values
        else None
    )


def summarize(rows):
    result = summary(rows)
    good = [r for r in rows if r.get("converged")]
    # A failed/nonconverged attempt never disappears from the primary count.
    result["bad_attempts"] = sum(
        not r.get("converged") or r["self_penetration_m"] > 0.002 for r in rows
    )
    result["all_returned_over_2mm"] = sum(r.get("self_penetration_m", 0) > 0.002 for r in rows)
    for key in EXTRA_METRICS:
        result[key] = distribution([r[key] for r in good if r.get(key) is not None])
    confusion = np.sum([r["pinch_confusion"] for r in good], axis=0) if good else np.zeros(4)
    tp, fn, fp, tn = [int(v) for v in confusion]
    result["pinch_3cm_proxy"] = {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
    }
    result["triangle_checks"] = sum(r.get("triangle_check") is not None for r in good)
    result["triangle_intersections"] = sum(
        r["triangle_check"]["triangle_surface_intersection"]
        for r in good
        if r.get("triangle_check") is not None
    )
    return result


def extra_metrics(geometry, posture, local):
    points = geometry.forward(posture)
    rotation, translation = rigid_alignment(points[FIT_INDICES], local[FIT_INDICES])
    registered = points @ rotation.T + translation
    expected_vectors = local[PAIRS[:, 1]] - local[PAIRS[:, 0]]
    actual_vectors = points[PAIRS[:, 1]] - points[PAIRS[:, 0]]
    human_pinch = np.linalg.norm(local[TIP_INDICES[1:]] - local[4], axis=1) < 0.03
    robot_pinch = np.linalg.norm(points[TIP_INDICES[1:]] - points[4], axis=1) < 0.03
    near = np.minimum(posture - geometry.limits[:, 0], geometry.limits[:, 1] - posture)
    return {
        "registered_point_rmse_m": float(
            np.sqrt(np.mean(np.sum((registered[FIT_INDICES] - local[FIT_INDICES]) ** 2, axis=1)))
        ),
        "tip_vector_rmse_m": float(
            np.sqrt(np.mean(np.sum((actual_vectors - expected_vectors) ** 2, axis=1)))
        ),
        "near_limit_fraction": float(np.mean(near < 1e-4)),
        "pinch_confusion": [
            int(np.sum(x))
            for x in (
                human_pinch & robot_pinch,
                human_pinch & ~robot_pinch,
                ~human_pinch & robot_pinch,
                ~human_pinch & ~robot_pinch,
            )
        ],
    }


def prior_geometry(geometry, poses):
    values = []
    for pose in poses:
        geometry.forward(pose)
        values.append(geometry.self_penetration()[0])
    return {
        "frames": len(values),
        "over_2mm": sum(v > 0.002 for v in values),
        "depth_p95_m": float(np.quantile(values, 0.95)),
        "depth_max_m": float(np.max(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/comparison.npz")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normalization", choices=("uniform", "uniform_palm"), default="uniform")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Use an empty output directory to preserve experiment evidence")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    source = np.load(args.input, allow_pickle=False)
    records = json.loads(str(source["records"]))
    selected = np.array([i for i, r in enumerate(records) if r["split"] in ("fit", "validation")])
    variants = {
        f"{mode}_w{weight:g}": {"mode": mode, "collision_weight": weight}
        for mode in MODES
        for weight in WEIGHTS
    }
    geometry = BoyaHandGeometry()
    checker = TriangleSurfaceAudit(geometry.model, geometry.data)
    urdf = args.output_dir / "hand.urdf"
    protocol = {
        "kind": "three-mode collision sweep with fit-only frozen selection",
        "input_path": str(args.input),
        "input_sha256": sha256(args.input),
        "fit_subjects": [7, 8],
        "validation_subjects": [9],
        "test_subject_10_used": False,
        "normalization": args.normalization,
        "scale": 1.0,
        "free_root": True,
        "vector_translation_gauge": "three unobservable dummy translations fixed at zero",
        "normal_delta": 0.0,
        "continuity_weight": 0.0,
        "low_pass_filter": False,
        "ftol_abs": 1e-12,
        "max_evaluations": 300,
        "reset_at_clip_boundaries": True,
        "collision_weights": list(WEIGHTS),
        "variants": variants,
        "selection_lexicographic_on_fit_only": [
            "bad attempts: nonconverged OR depth > 2 mm",
            "mean source-normalized thumb/finger aperture MAE",
            "mean unweighted wrist/tip vector RMSE",
            "lower collision weight",
        ],
        "native_mode_objectives_not_rescaled": True,
        "dexpilot_projection_and_native_weights_unchanged": True,
        "native_scalar_losses_not_used_for_cross_mode_ranking": True,
        "robot_mimic_limits_unchanged": True,
        "physical_rollout": False,
        "pca_rank": 6,
        "pca_beta": 0.5,
        "formal_prior_approved": False,
        "urdf": derive_hand_urdf(urdf),
        "versions": dependency_versions(),
        "source_sha256": {
            str(p): sha256(p)
            for p in (
                Path(__file__),
                Path("src/boya_blind_grasp/retargeting.py"),
                Path("src/boya_blind_grasp/retargeting_refinement.py"),
                Path("scripts/audit_landmark_alignment.py"),
                Path("scripts/compare_retargeting_refinements.py"),
            )
        },
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    postures = np.full((len(variants), len(selected), 16), np.nan)
    transforms = np.full((len(variants), len(selected), 4, 4), np.nan)
    rows = {name: [{**records[i], "original_index": int(i)} for i in selected] for name in variants}
    summaries, choices = {}, {}
    for split in ("fit", "validation"):
        for number, (name, spec) in enumerate(variants.items()):
            adapter = RefinedRetargeter(
                spec["mode"], urdf, collision_weight=spec["collision_weight"]
            )
            previous_clip, previous_pose, previous_frame = None, None, None
            for j, i in enumerate(selected):
                record = records[i]
                if record["split"] != split:
                    continue
                if record["clip"] != previous_clip:
                    adapter.reset()
                    previous_clip, previous_pose = record["clip"], None
                raw = geometry.targets(
                    source["human"][i], normalization=args.normalization, scale=1.0
                )
                row = {**rows[name][j], "failure": None}
                started = time.perf_counter()
                try:
                    posture, status = adapter.solve(raw)
                    elapsed = time.perf_counter() - started
                    root = adapter.palm_transform(root=status["root_parameters"])
                    local = (raw - root[:3, 3]) @ root[:3, :3]
                    row.update(status)
                    row.update(extra_metrics(geometry, posture, local))
                    row.update(metrics(geometry, posture, local))
                    row["triangle_check"] = checker.worst_hand_pair(
                        set(geometry.index.contact_bodies)
                    )
                    row["sample_change_per_source_frame_rad"] = (
                        float(
                            np.sqrt(np.mean((posture - previous_pose) ** 2))
                            / (record["frame"] - previous_frame)
                        )
                        if previous_pose is not None
                        else None
                    )
                    row["wall_seconds"] = elapsed
                    row["native_objective"] = float(adapter.optimizer.opt.last_optimum_value())
                    row["projected_pairs"] = (
                        int(adapter.optimizer.projected.sum())
                        if spec["mode"] == "dexpilot"
                        else None
                    )
                    postures[number, j], transforms[number, j] = posture, root
                    previous_pose, previous_frame = posture, record["frame"]
                except (ValueError, RuntimeError) as exc:
                    row["failure"] = str(exc)
                    row["wall_seconds"] = time.perf_counter() - started
                    adapter.reset()
                    previous_pose = None
                rows[name][j] = row
            stats = summarize([r for r in rows[name] if r["split"] == split])
            summaries.setdefault(name, {})[split] = stats
            print(
                split,
                name,
                {
                    k: stats[k]
                    for k in ("frames", "converged", "over_2mm", "budget_exhausted", "bad_attempts")
                },
                flush=True,
            )
            (args.output_dir / "progress.json").write_text(
                json.dumps(
                    {"completed_split": split, "completed_variant": name, "summaries": summaries},
                    indent=2,
                )
                + "\n"
            )
        if split == "fit":
            for mode in MODES:
                options = [name for name, spec in variants.items() if spec["mode"] == mode]

                def key(name):
                    stats = summaries[name]["fit"]
                    return (
                        stats["bad_attempts"],
                        stats["source_aperture_mae"]["mean"]
                        if stats["converged"]
                        else float("inf"),
                        stats["tip_vector_rmse_m"]["mean"] if stats["converged"] else float("inf"),
                        variants[name]["collision_weight"],
                    )

                choices[mode] = min(options, key=key)
            # Immutable choices file is written before any validation solve.
            (args.output_dir / "fit_selection.json").write_text(
                json.dumps({"choices": choices, "fit_summaries": summaries}, indent=2) + "\n"
            )
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.normal(0, np.exp(-0.5), (256, 17)), dtype=torch.float64)
    probes = decode_action(logits, geometry.limits).numpy()[:, :16]
    priors = {}
    for mode, name in choices.items():
        number = list(variants).index(name)
        fit = [j for j, r in enumerate(rows[name]) if r["split"] == "fit" and r.get("converged")]
        held = [
            j for j, r in enumerate(rows[name]) if r["split"] == "validation" and r.get("converged")
        ]
        if len(fit) <= 6 or not held:
            priors[mode] = {"skipped": "Insufficient converged fit or validation poses"}
            continue
        prior = PosturePrior.fit(postures[number, fit], 6, beta=0.5)
        mixed = prior.project(postures[number, held])
        clipped = np.clip(mixed, *geometry.limits.T)
        priors[mode] = {
            "selected_variant": name,
            "fit_frames": len(fit),
            "validation_frames": len(held),
            "collision_filter_applied": False,
            "validation_before_clip_out_of_bounds": int(
                np.any(
                    (mixed < geometry.limits[:, 0]) | (mixed > geometry.limits[:, 1]), axis=1
                ).sum()
            ),
            "validation_mixed_rmse_rad": float(
                np.sqrt(np.mean((clipped - postures[number, held]) ** 2))
            ),
            "validation_mix_clip": prior_geometry(geometry, clipped),
            "prescribed_gaussian_probe_mix_clip": prior_geometry(
                geometry, np.clip(prior.project(probes), *geometry.limits.T)
            ),
        }
    paired = [
        j
        for j, i in enumerate(selected)
        if records[i]["split"] == "validation"
        and all(rows[name][j].get("converged") for name in choices.values())
    ]
    result = {
        "protocol": protocol,
        "choices_frozen_before_validation": choices,
        "summaries": summaries,
        "pca": priors,
        "no_prior_gaussian_probe": prior_geometry(geometry, probes),
        "common_converged_validation_indices": [int(selected[j]) for j in paired],
        "paired_validation_summaries": {
            mode: summarize([rows[name][j] for j in paired]) for mode, name in choices.items()
        },
        "rows": rows,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "postures.npz",
        postures=postures,
        root_transforms=transforms,
        original_indices=selected,
        variants=np.array(list(variants)),
    )
    print("fit-only selected variants", choices, flush=True)


if __name__ == "__main__":
    main()
