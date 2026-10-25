"""Add DexYCB subjects 01–06 to the frozen fit set and refit the trial PCA.

Subjects 07–10 and their already selected collision weights stay frozen.
Subject 09 is only used to score the refit prior. Subject 10 is not solved.
Rank 6 and beta 0.5 stay the unpublished engineering choice and the paper
blend. This does not approve a formal prior or start PPO.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.prior import fit_prior
from boya_blind_grasp.retargeting import BoyaHandGeometry, derive_hand_urdf, sample_dexycb
from boya_blind_grasp.retargeting_refinement import RefinedRetargeter
from boya_blind_grasp.robot import FINGER_JOINTS

FROZEN_VARIANTS = {
    "position": {"name": "position_w25", "weight": 25.0},
    "vector": {"name": "vector_w250", "weight": 250.0},
}


def penetration(geometry, poses):
    depths = []
    for pose in poses:
        geometry.forward(np.asarray(pose, dtype=float))
        depths.append(geometry.self_penetration()[0])
    depths = np.asarray(depths, dtype=float)
    return {
        "frames": int(len(depths)),
        "over_2mm": int(np.sum(depths > 0.002)),
        "max_m": float(depths.max()) if len(depths) else None,
    }


def converged_rows(poses, mask, rows):
    if len(poses) != len(rows) or np.shape(mask) != (len(poses),):
        raise ValueError("Postures, split mask and solver rows must align")
    converged = np.array(
        [row.get("converged", False) and row.get("failure") is None for row in rows], dtype=bool
    )
    return poses[mask & converged & np.isfinite(poses).all(axis=1)]


def solve_new_frames(adapter, geometry, human, records):
    postures = np.full((len(records), 16), np.nan)
    rows = []
    previous_clip = None
    for index, (joints, record) in enumerate(zip(human, records, strict=True)):
        if record["clip"] != previous_clip:
            adapter.reset()
            previous_clip = record["clip"]
        raw = geometry.targets(joints, normalization="uniform_palm", scale=1.0)
        row = {**record, "failure": None, "converged": False}
        try:
            posture, status = adapter.solve(raw)
            row.update(status)
            postures[index] = posture
        except (ValueError, RuntimeError) as exc:
            row["failure"] = str(exc)
            adapter.reset()
            previous_clip = None
        rows.append(row)
        if (index + 1) % 25 == 0:
            done = sum(item.get("converged") for item in rows)
            print(f"  {index + 1}/{len(records)} converged {done}", flush=True)
    return postures, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/dexycb/extracted"))
    parser.add_argument(
        "--frozen-postures",
        type=Path,
        default=Path("runs/three_mode_palm_comparison_2026-10-22/postures.npz"),
    )
    parser.add_argument(
        "--frozen-frames",
        type=Path,
        default=Path("runs/retargeting_2026-10-22/comparison.npz"),
    )
    parser.add_argument(
        "--frozen-report",
        type=Path,
        default=Path("runs/three_mode_palm_comparison_2026-10-22/report.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    args.output.mkdir(parents=True)
    added_records, added_human, selection = sample_dexycb(
        args.data_root, subjects=(1, 2, 3, 4, 5, 6)
    )
    if any(record["split"] != "fit" for record in added_records):
        raise RuntimeError("Subjects 01–06 must enter the fit split only")
    if any(
        "subject-09" in record["subject"] or "subject-10" in record["subject"]
        for record in added_records
    ):
        raise RuntimeError("Validation and held-out subjects were sampled")
    frames = np.load(args.frozen_frames, allow_pickle=False)
    frozen_records = json.loads(str(frames["records"]))
    bank = np.load(args.frozen_postures, allow_pickle=False)
    frozen_report = json.loads(args.frozen_report.read_text())
    variants = [str(name) for name in bank["variants"]]
    selected = [
        i for i, record in enumerate(frozen_records) if record["split"] in ("fit", "validation")
    ]
    if list(bank["original_indices"]) != selected:
        raise RuntimeError("Frozen posture rows do not match the frozen frame order")
    for spec in FROZEN_VARIANTS.values():
        rows = frozen_report["rows"][spec["name"]]
        if len(rows) != len(selected) or any(
            row["original_index"] != index or row["label"] != frozen_records[index]["label"]
            for row, index in zip(rows, selected, strict=True)
        ):
            raise RuntimeError("Frozen solver report does not match the posture frame order")
    fit_mask = np.array([frozen_records[i]["split"] == "fit" for i in selected])
    validation_mask = np.array([frozen_records[i]["split"] == "validation" for i in selected])
    if set(
        frozen_records[i]["subject"] for i in selected if frozen_records[i]["split"] == "fit"
    ) != {
        "20200928-subject-07",
        "20201002-subject-08",
    }:
        raise RuntimeError("Frozen fit subjects changed")
    geometry = BoyaHandGeometry()
    urdf = args.output / "hand.urdf"
    derive_hand_urdf(urdf)
    np.savez_compressed(
        args.output / "added_frames.npz",
        human=added_human,
        records=json.dumps(added_records),
        selection=json.dumps(selection),
    )
    report = {
        "kind": "DexYCB 01-06 fit expansion of the frozen palm-condition prior",
        "paper_split": False,
        "formal_prior_approved": False,
        "beta": 0.5,
        "rank": 6,
        "rank_source": "engineering choice; original paper rank unpublished",
        "normalization": "uniform_palm",
        "new_fit_subjects": [1, 2, 3, 4, 5, 6],
        "reused_fit_subjects": [7, 8],
        "validation_subject": 9,
        "test_subject_10_solved": False,
        "added_frames": len(added_records),
        "added_rejected_annotations": len(selection["rejected_annotations"]),
        "frozen_postures_sha256": sha256(args.frozen_postures),
        "frozen_frames_sha256": sha256(args.frozen_frames),
        "frozen_report_sha256": sha256(args.frozen_report),
        "variants": {},
    }
    for mode, spec in FROZEN_VARIANTS.items():
        print(f"[solve] {spec['name']}", flush=True)
        number = variants.index(spec["name"])
        adapter = RefinedRetargeter(mode, urdf, collision_weight=spec["weight"])
        new_postures, new_rows = solve_new_frames(adapter, geometry, added_human, added_records)
        frozen_rows = frozen_report["rows"][spec["name"]]
        old_fit = converged_rows(bank["postures"][number], fit_mask, frozen_rows)
        new_fit = converged_rows(new_postures, np.ones(len(new_rows), dtype=bool), new_rows)
        excluded_budget = sum(
            bool(row.get("budget_exhausted"))
            for row, is_fit in zip(frozen_rows, fit_mask, strict=True)
            if is_fit
        )
        combined = np.vstack((new_fit, old_fit))
        posture_path = args.output / f"{mode}_fit_postures.npy"
        np.save(posture_path, combined, allow_pickle=False)
        metadata = {
            "source_dataset": "DexYCB",
            "hand": "Boya V3.2 right",
            "retargeted": True,
            "joint_names": list(FINGER_JOINTS),
            "postures_sha256": sha256(posture_path),
            "retargeting_method": f"{spec['name']} uniform_palm; subjects 01-08 fit"
            + ("; budget-exhausted frame excluded" if excluded_budget else ""),
            "fit_subjects": [1, 2, 3, 4, 5, 6, 7, 8],
            "validation_subjects": [9],
            "test_subject_10_used": False,
            "experimental_only": True,
            "formal_prior_approved": False,
            "collision_filtering": False,
            "retargeting_source": "Boya adaptation; author objective unpublished",
        }
        prior_path = args.output / f"{mode}_rank6.npz"
        prior = fit_prior(combined, metadata, 6, prior_path)
        validation = converged_rows(bank["postures"][number], validation_mask, frozen_rows)
        mixed = np.clip(prior.project(validation), *geometry.limits.T)
        old_prior = PosturePrior.fit(old_fit, 6, beta=0.5)
        old_mixed = np.clip(old_prior.project(validation), *geometry.limits.T)
        report["variants"][mode] = {
            "selected_variant": spec["name"],
            "collision_weight": spec["weight"],
            "new_frames": len(new_rows),
            "new_converged": sum(row.get("converged") for row in new_rows),
            "new_failures": sum(row["failure"] is not None for row in new_rows),
            "reused_fit_frames": int(len(old_fit)),
            "excluded_reused_budget_exhausted": excluded_budget,
            "excluded_new_nonconverged": int(len(new_rows) - len(new_fit)),
            "combined_fit_frames": int(len(combined)),
            "validation_frames": int(len(validation)),
            "old_fit_validation_mix_clip": penetration(geometry, old_mixed),
            "expanded_fit_validation_mix_clip": penetration(geometry, mixed),
            "prior_sha256": sha256(prior_path),
        }
        (args.output / f"{mode}_new_rows.json").write_text(json.dumps(new_rows) + "\n")
        print(mode, json.dumps(report["variants"][mode]), flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"wrote": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
