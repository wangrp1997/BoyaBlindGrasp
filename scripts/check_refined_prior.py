"""Audit the actual beta/clip pipeline and export a clearly experimental prior.

Rank 6 is a declared engineering choice, not inferred from held-out performance.
No collision-based frame filtering is used. Budget candidates are excluded and
listed, so loss of closed postures can be checked independently of fitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.prior import fit_prior
from boya_blind_grasp.retargeting import BoyaHandGeometry
from boya_blind_grasp.robot import FINGER_JOINTS


def geometry_summary(geometry, postures):
    depths, flexions = [], []
    for pose in postures:
        geometry.forward(pose)
        depths.append(geometry.self_penetration()[0])
        flexions.append(float(np.mean(pose[[2, 3, 5, 6, 8, 9, 11, 12, 14, 15]])))
    return {
        "frames": len(postures),
        "over_2mm": sum(x > 0.002 for x in depths),
        "depth_p95_m": float(np.quantile(depths, 0.95)),
        "depth_max_m": float(np.max(depths)),
        "mean_flexion_rad": float(np.mean(flexions)),
        "flexion_p10_p50_p90_rad": np.quantile(flexions, [0.1, 0.5, 0.9]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("runs/retargeting_2026-10-22/objective_comparison.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    arrays = np.load(args.report.with_suffix(".npz"), allow_pickle=False)
    geometry = BoyaHandGeometry()
    rng = np.random.default_rng(0)
    # Probe actual decoder, using the configured initial Gaussian logit scale.
    # These are prescribed logits, not a trained policy or a grasp evaluation.
    raw = torch.tensor(rng.normal(0, np.exp(-0.5), (256, 17)), dtype=torch.float64)
    probes = decode_action(raw, geometry.limits).numpy()[:, :16]
    results, candidate = {}, None
    for number, name in enumerate(arrays["variants"]):
        name = str(name)
        rows = report["rows"][name]
        fit = [j for j, r in enumerate(rows) if r["split"] == "fit" and r.get("converged")]
        validation = [
            j for j, r in enumerate(rows) if r["split"] == "validation" and r.get("converged")
        ]
        training = arrays["postures"][number, fit]
        held = arrays["postures"][number, validation]
        variants = {}
        for rank in (3, 6, 9, 12):
            prior = PosturePrior.fit(training, rank, beta=0.5)
            mixed = prior.project(held)
            clipped = np.clip(mixed, *geometry.limits.T)
            test = np.clip(prior.project(probes), *geometry.limits.T)
            variants[str(rank)] = {
                "validation_mixed_rmse_rad": float(np.sqrt(np.mean((clipped - held) ** 2))),
                "validation_before_clip_out_of_bounds": int(
                    np.any(
                        (mixed < geometry.limits[:, 0]) | (mixed > geometry.limits[:, 1]), axis=1
                    ).sum()
                ),
                "validation_after_mix_clip": geometry_summary(geometry, clipped),
                "decoded_gaussian_probe_after_mix_clip": geometry_summary(geometry, test),
            }
            if name == "collision" and rank == 6:
                candidate = (training, [rows[j] for j in fit], prior)
        results[name] = {
            "fit_frames": len(fit),
            "validation_frames": len(validation),
            "excluded": [
                {
                    "original_index": r["original_index"],
                    "split": r["split"],
                    "reason": "budget" if r.get("budget_exhausted") else r.get("failure"),
                }
                for r in rows
                if not r.get("converged")
            ],
            "raw_validation": geometry_summary(geometry, held),
            "raw_fit": geometry_summary(geometry, training),
            "ranks": variants,
        }
        print(name, "rank6", variants["6"], flush=True)
    if candidate is None:
        raise RuntimeError("No converged candidate fit data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    postures, records, _ = candidate
    posture_path = args.output.parent / "collision_candidate_postures.npy"
    np.save(posture_path, postures, allow_pickle=False)
    metadata = {
        "source_dataset": "DexYCB",
        "hand": "Boya V3.2 right",
        "retargeted": True,
        "joint_names": list(FINGER_JOINTS),
        "postures_sha256": sha256(posture_path),
        "retargeting_method": "free-root Position + existing-hull signed-distance penalty",
        "objective_report_sha256": sha256(args.report),
        "source_records": records,
        "fit_subjects": [7, 8],
        "validation_subjects": [9],
        "test_subject_10_used": False,
        "experimental_only": True,
        "formal_prior_approved": False,
        "collision_filtering": False,
        "excluded_budget_candidates": sum(
            row.get("budget_exhausted", False) for row in report["rows"]["collision"]
        ),
        "retargeting_source": "Boya adaptation; author objective unpublished",
    }
    prior_path = args.output.parent / "collision_prior_rank6.npz"
    fit_prior(postures, metadata, 6, prior_path)
    loaded = PosturePrior.load(prior_path)
    assert loaded.basis.shape == (6, 16)
    output = {
        "kind": "experimental PCA and actual beta/clip pipeline audit",
        "protocol": {
            "ranks": [3, 6, 9, 12],
            "predeclared_trial_rank": 6,
            "beta": 0.5,
            "decoder_probe_logits": (
                "256 prescribed N(0, exp(-0.5)^2) samples, seed 0; "
                "not trained-policy samples"
            ),
            "score_projected": False,
            "runtime_limits_applied": True,
            "physical_rollout": False,
        },
        "report_sha256": sha256(args.report),
        "script_sha256": sha256(Path(__file__)),
        "results": results,
        "decoded_gaussian_no_prior": geometry_summary(geometry, probes),
        "prior_path": str(prior_path),
        "prior_sha256": sha256(prior_path),
        "postures_sha256": sha256(posture_path),
        "default_changed": False,
        "formal_prior_approved": False,
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
