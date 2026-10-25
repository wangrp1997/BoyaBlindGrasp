"""Isolate noslip's effect on the 38 pinned DexGraspBench tabletop poses."""

import argparse
import json
import statistics
from pathlib import Path

import mujoco
import numpy as np
from compare_dexgraspbench_rest import COMMIT, sha256, simulate, upstream_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("downloads/dexgraspbench_rest_20261024"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.root / "source/src/util/hand_util.py"
    cls = upstream_class(source.resolve())
    assets = args.root / "assets/DGN_2k/processed_data"
    samples = sorted((args.root / "source/output").rglob("0.npy"))
    if len(samples) != 5:
        raise ValueError(f"Expected the five pinned examples, got {len(samples)}")
    report = {
        "commit": COMMIT, "mujoco_version": mujoco.__version__,
        "source_sha256": sha256(source), "script_sha256": sha256(__file__),
        "helper_sha256": sha256(Path(__file__).with_name("compare_dexgraspbench_rest.py")),
        "scope": "CPU object-only, original assets/poses/load; only noslip_iterations differs",
        "seconds": 5.0, "cases": [],
    }
    for sample in samples:
        grasp = np.load(sample, allow_pickle=True).item()
        object_id = sample.parent.parent.name
        obj_path = assets / object_id
        info_path = obj_path / "info/simplified.json"
        info = json.loads(info_path.read_text())
        coef = info["mass"] / (info["density"] * info["scale"] ** 3)
        density = 0.1 / (coef * grasp["obj_scale"] ** 3)
        scene = cls(obj_path=str(obj_path.resolve()), obj_scale=grasp["obj_scale"],
                    obj_density=density, hand_xml_path=None, hand_mocap=False,
                    exclude_table_contact=None, friction_coef=[0.6, 0.02],
                    has_floor_z0=True)
        if scene.model.opt.noslip_iterations != 2 or scene.model.opt.impratio != 10:
            raise ValueError("Pinned upstream options changed")
        poses_path = obj_path / "info/tabletop_pose.json"
        poses = np.array(json.loads(poses_path.read_text()))
        poses[:, :3] *= grasp["obj_scale"]
        for index, pose in enumerate(poses):
            for iterations in (2, 0):
                scene.model.opt.noslip_iterations = iterations
                trajectory = args.output / f"{object_id}_pose{index:03}_noslip{iterations}.npz"
                result = simulate(scene, pose, "tabletop_weight", 5.0, trajectory)
                with np.load(trajectory) as arrays:
                    for name in ("state", "support_force"):
                        if not np.isfinite(arrays[name]).all():
                            raise ValueError(f"Nonfinite {name} in {trajectory}")
                report["cases"].append({
                    "object_id": object_id, "pose_index": index,
                    "noslip_iterations": iterations, "impratio": 10.0,
                    "sample_sha256": sha256(sample), "poses_sha256": sha256(poses_path),
                    "info_sha256": sha256(info_path), "trajectory": str(trajectory),
                    "trajectory_sha256": sha256(trajectory), **result,
                })
        print(json.dumps({"object": object_id, "poses": len(poses)}), flush=True)
    report["summary"] = {}
    for iterations in (2, 0):
        cases = [c for c in report["cases"] if c["noslip_iterations"] == iterations]
        report["summary"][str(iterations)] = {
            "count": len(cases),
            "last_second_median_translation_mm": statistics.median(
                c["last_one_second"]["translation_mm"] for c in cases),
            "last_second_max_translation_mm": max(
                c["last_one_second"]["translation_mm"] for c in cases),
            "last_second_max_rotation_deg": max(
                c["last_one_second"]["rotation_deg"] for c in cases),
            "original_velocity_window_pass": sum(
                c["first_velocity_hold_within_5s"] is not None for c in cases),
            "last_second_steps_without_contacts": sum(
                c["last_second_steps_without_contacts"] for c in cases),
        }
    if any(s["count"] != 38 for s in report["summary"].values()):
        raise ValueError("Expected all 38 tabletop poses in both conditions")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
