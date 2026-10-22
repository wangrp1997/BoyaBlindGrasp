"""Probe initialisation and dense source sequences for the nine known failures.

This diagnoses the unchanged Position loss, rather than selecting new target
geometry. All original cases, source frames, budgets and failures are retained.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_landmark_alignment import metrics

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.prior import load_dexycb_joints
from boya_blind_grasp.retargeting import BoyaHandGeometry, DexBoyaRetargeter


def result(adapter, geometry, checker, posture, status, raw):
    root = adapter.palm_transform(root=status["root_parameters"])
    local = (raw - root[:3, 3]) @ root[:3, :3]
    return {
        **status,
        **metrics(geometry, posture, local),
        "objective": float(adapter.optimizer.opt.last_optimum_value()),
        "triangle_check": checker.worst_hand_pair(set(geometry.index.contact_bodies)),
        "posture": posture.tolist(),
    }


def main():
    from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/landmark_alignment.json")
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets/dexycb/extracted"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    original = np.load(args.input.parent / "comparison.npz", allow_pickle=False)
    saved = np.load(args.input.with_suffix(".npz"), allow_pickle=False)
    cases = [
        (j, row)
        for j, row in enumerate(report["rows"]["free_root"])
        if row.get("self_penetration_m", 0) > 0.002
    ]
    geometry = BoyaHandGeometry()
    adapter = DexBoyaRetargeter(
        "position",
        args.input.parent / "landmark_audit_hand.urdf",
        free_root=True,
        function_tolerance=1e-12,
    )
    checker = TriangleSurfaceAudit(geometry.model, geometry.data)
    rng = np.random.default_rng(0)
    multi = []
    for j, row in cases:
        raw = geometry.targets(original["human"][row["original_index"]], normalization="uniform")
        q = saved["postures"][3, j]
        root = np.array(row["root_parameters"])
        candidates = []
        for start in ("zero", "refine_saved", "open_saved_root", "mid_saved_root", "perturb_saved"):
            adapter.reset()
            if start != "zero":
                adapter.last[adapter.root_parameters] = root
            if start == "refine_saved":
                adapter.last[adapter.finger_parameters] = q
            elif start == "mid_saved_root":
                adapter.last[adapter.finger_parameters] = geometry.limits.mean(axis=1)
            elif start == "perturb_saved":
                adapter.last[adapter.finger_parameters] = np.clip(
                    q + rng.normal(0, 0.25, 16), *geometry.limits.T
                )
            try:
                posture, status = adapter.solve(raw)
                candidates.append(
                    {"start": start, **result(adapter, geometry, checker, posture, status, raw)}
                )
            except (ValueError, RuntimeError) as exc:
                candidates.append({"start": start, "failure": str(exc)})
        multi.append({"original": row, "candidates": candidates})
        print(
            "multistart",
            row["original_index"],
            [
                (c["start"], round(c.get("self_penetration_m", np.nan) * 1000, 2))
                for c in candidates
            ],
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"phase": "multistart_complete", "multistart": multi}, indent=2) + "\n"
    )
    dense, source_records = [], []
    for clip in sorted({row["clip"] for _, row in cases}):
        selected = [row for _, row in cases if row["clip"] == clip]
        targets = {row["frame"]: row for row in selected}
        stop = max(targets)
        camera = selected[0]["camera"]
        adapter.reset()
        valid, invalid, budget = 0, 0, 0
        for path in sorted((args.data_root / clip / camera).glob("labels_*.npz")):
            frame = int(path.stem.split("_")[-1])
            if frame > stop:
                break
            try:
                human = load_dexycb_joints(path)
                raw = geometry.targets(human, normalization="uniform")
            except ValueError:
                invalid += 1
                continue
            source_records.append(
                {"label": str(path.relative_to(args.data_root)), "sha256": sha256(path)}
            )
            try:
                posture, status = adapter.solve(raw)
                valid += 1
                budget += int(status["budget_exhausted"])
                if frame in targets:
                    dense.append(
                        {
                            "original_index": targets[frame]["original_index"],
                            "clip": clip,
                            "frame": frame,
                            **result(adapter, geometry, checker, posture, status, raw),
                        }
                    )
            except (ValueError, RuntimeError) as exc:
                if frame in targets:
                    dense.append(
                        {"original_index": targets[frame]["original_index"], "failure": str(exc)}
                    )
                adapter.reset()
        if not valid:
            raise FileNotFoundError(f"No usable labels in {args.data_root / clip / camera}")
        print("dense", clip, {"valid": valid, "invalid": invalid, "budget": budget}, flush=True)
    output = {
        "kind": "known failure initialisation and dense-sequence diagnosis",
        "input_sha256": sha256(args.input),
        "script_sha256": sha256(Path(__file__)),
        "protocol": {
            "scale": 1.0,
            "mode": "free-root Position",
            "random_seed": 0,
            "ftol_abs": 1e-12,
            "max_evaluations": 300,
            "cases": len(cases),
            "new_objective": False,
            "validation_cases_are_diagnostic_only": True,
        },
        "multistart": multi,
        "dense": dense,
        "dense_source_records": source_records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
