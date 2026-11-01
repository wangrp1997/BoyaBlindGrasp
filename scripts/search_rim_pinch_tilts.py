"""Bounded extra palm-angle search after the level rim/pinch diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from validate_rim_pinch import PinchGeometry, copy_initial, run, seeds, write_json

from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cases", nargs="+", default=["029_plate:0", "029_plate:1", "030_fork:0", "030_fork:1"]
    )
    p.add_argument("--evaluations", type=int, default=45)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_config(args.workspace / "configs/lift_reward_multistable_formal.toml")
    config["prior"]["path"] = str(root / "runs/prior_coverage_20261023/position_rank6.npz")
    ids = sorted({s.split(":")[0] for s in args.cases})
    bank = ObjectBank(root / "datasets", config, object_ids=ids, scales=[1.0])
    templates = json.loads((root / "configs/cpu_grasp_baseline.json").read_text())
    template = np.array([templates["grasp_fingers"][n] for n in FINGER_JOINTS])
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for case in args.cases:
        object_id, support = case.split(":")
        support = int(support)
        idx = next(i for i, v in enumerate(bank.variants) if v.object_id == object_id)
        common = PaperTaskEnv(bank, seed=0, evaluation=True)
        common.reset(variant=idx, randomize=False, support_pose=support)
        g = PinchGeometry(common)
        case_dir = args.output / f"{object_id}_pose{support}"
        case_dir.mkdir(parents=True, exist_ok=True)
        candidates = []
        path = case_dir / "candidates.json"
        if path.exists():
            candidates = json.loads(path.read_text())
        else:
            anchors = seeds(common, g, template)
            if object_id == "030_fork":
                anchors = [anchors[0], anchors[2]]  # head and handle, same initial yaw.
                angles = [(45.0, 60.0), (60.0, 90.0), (70.0, -90.0)]
            else:
                anchors = [anchors[0]]
                angles = [(30.0, 0.0), (60.0, 0.0), (45.0, 45.0), (45.0, -45.0)]
            for region, _, anchor, selected in anchors:
                for pitch, roll in angles:
                    rotation = (
                        Rotation.from_euler("y", pitch, degrees=True).as_matrix()
                        @ common.reach_rotation
                        @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
                    )
                    for thumb in (0.0, -0.85):
                        raw = template.copy()
                        raw[0] = thumb
                        c = g.fit_pinch(
                            rotation, raw, anchor, selected, evaluations=args.evaluations
                        )
                        c["name"] = f"{region}_pitch{pitch:g}_roll{roll:g}_thumb{thumb:g}"
                        candidates.append(c)
                        write_json(path, candidates)
                        print(json.dumps(dict(case=case, **c)), flush=True)
        candidates.sort(key=lambda c: (not c["geometric_candidate"], c["cost"]))
        record = dict(case=case, candidates=candidates, branches=[])
        if not args.plan_only:
            c = candidates[0]
            for branch in ("fixed", "fitted"):
                out = case_dir / c["name"] / branch
                report = out / "report.json"
                if report.exists():
                    result = json.loads(report.read_text())
                else:
                    env = PaperTaskEnv(bank, seed=0, evaluation=True)
                    env.reset(variant=idx, randomize=False, support_pose=support)
                    state_hash = copy_initial(common, env)
                    pos = (
                        common.reach_position.copy()
                        if branch == "fixed"
                        else np.asarray(c["palm_position"])
                    )
                    rot = (
                        common.reach_rotation.copy()
                        if branch == "fixed"
                        else np.asarray(c["palm_rotation"])
                    )
                    result = run(env, pos, rot, np.asarray(c["raw_fingers"]), out)
                    result["initial_integration_sha256"] = state_hash
                    write_json(report, result)
                record["branches"].append(dict(candidate=c["name"], branch=branch, **result))
        results.append(record)
        write_json(case_dir / "report.json", record)
        write_json(
            args.output / "report.json",
            dict(
                results=results,
                scope=__doc__,
                helper_sha256=hashlib.sha256(
                    (root / "scripts/validate_rim_pinch.py").read_bytes()
                ).hexdigest(),
                learned_policy=False,
                production_physics_driver_and_pca=True,
            ),
        )


if __name__ == "__main__":
    main()
