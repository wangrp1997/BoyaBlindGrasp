"""Build per-variant table poses from genuinely stable simulated trajectories."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    bank = ObjectBank(args.data_root, load_config())
    variants = {(variant.object_id, variant.scale): variant for variant in bank.variants}
    candidates, expected, sources = {}, set(), []
    for run in args.runs:
        report = json.loads((run / "report.json").read_text())
        trace = np.load(run / "object_motion_1ms.npy", mmap_mode="r")
        steps = round(2 / report["physics_dt"])
        if len(trace) < steps + 1:
            raise ValueError("Source must contain at least two seconds of actual dynamics")
        position = np.zeros(report["worlds"])
        rotation = np.zeros(report["worlds"])
        for start in range(0, report["worlds"], 128):
            stop = min(start + 128, report["worlds"])
            poses = np.asarray(trace[-steps - 1:, start:stop, :7], dtype=float)
            position[start:stop] = np.linalg.norm(poses[..., :3] - poses[0, :, :3], axis=-1).max(0)
            q = poses[..., 3:7]
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            sign = np.where((q * q[0]).sum(-1, keepdims=True) >= 0, 1, -1)
            chord = np.linalg.norm(q * sign - q[0], axis=-1)
            rotation[start:stop] = (4 * np.arcsin(np.clip(chord / 2, 0, 1))).max(0)
        sources.append({"run": str(run), "report_sha256": sha256(run / "report.json"),
                        "configuration_sha256": sha256(run / "configuration.json")})
        for row in report["per_world"]:
            world = row["world"]
            key = (row["object_id"], row["scale"])
            expected.add(key)
            if (row["strict_gate_failed"] or position[world] > .0005
                    or rotation[world] > np.deg2rad(.5)):
                continue
            score = position[world] / .0005 + rotation[world] / np.deg2rad(.5)
            if key in candidates and candidates[key][0] <= score:
                continue
            candidates[key] = (score, {
                "object_id": key[0], "scale": key[1],
                "source_mesh_sha256": variants[key].source_sha256,
                "source_frame_center": variants[key].source_center.tolist(),
                "pose_wxyz": np.asarray(trace[-1, world, :7], dtype=float).tolist(),
                "source_run": str(run), "source_world": world, "source_frame": len(trace) - 1,
                "source_last_2s_position_excursion_mm": float(position[world] * 1000),
                "source_last_2s_rotation_excursion_deg": float(np.rad2deg(rotation[world])),
            })
    missing = sorted(expected - candidates.keys())
    catalog = {
        "scope": __doc__, "mode": "verified_support_pose_v1", "sources": sources,
        "object_frame": "mesh_com_v1",
        "script_sha256": sha256(__file__),
        "entries": [candidates[key][1] for key in sorted(candidates)],
        "missing": [{"object_id": key[0], "scale": key[1]} for key in missing],
        "limitations": ["Reconstructed pose preparation; not the author's published pose list.",
                        "Changes initial orientation distribution; keeps shape, mass and inertia.",
                        "One observed pose per variant is not universal dynamic stability."],
    }
    path = args.output / "catalog.json"
    path.write_text(json.dumps(catalog, indent=2) + "\n")
    print(json.dumps({"catalog": str(path), "models": len({key[0] for key in candidates}),
                      "variants": len(candidates), "missing": catalog["missing"]}), flush=True)


if __name__ == "__main__":
    main()
