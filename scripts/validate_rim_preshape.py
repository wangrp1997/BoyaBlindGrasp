"""Same-state paired check of scripted finger preshaping before descent.

Only the diagnostic's raw hand target schedule changes from the level test.
Physical state, PCA, production servo and all object mechanics remain intact.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from validate_rim_pinch import copy_initial, run, write_json

from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=["029_plate:0", "030_fork:0"])
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_config(args.workspace / "configs/lift_reward_multistable_formal.toml")
    config["prior"]["path"] = str(root / "runs/prior_coverage_20261023/position_rank6.npz")
    bank = ObjectBank(
        root / "datasets",
        config,
        object_ids=sorted({s.split(":")[0] for s in args.cases}),
        scales=[1.0],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for case in args.cases:
        oid, support = case.split(":")
        idx = next(i for i, v in enumerate(bank.variants) if v.object_id == oid)
        common = PaperTaskEnv(bank, seed=0, evaluation=True)
        common.reset(variant=idx, randomize=False, support_pose=int(support))
        case_name = f"{oid}_pose{support}"
        cs = json.loads((args.input / case_name / "candidates.json").read_text())
        cs.sort(key=lambda c: (not c["geometric_candidate"], c["cost"]))
        c = cs[0]
        record = dict(case=case, candidate=c, branches=[])
        for branch in ("fixed", "fitted"):
            env = PaperTaskEnv(bank, seed=0, evaluation=True)
            env.reset(variant=idx, randomize=False, support_pose=int(support))
            state_hash = copy_initial(common, env)
            # Change only a commanded posture; no actual qpos/qvel write.
            # run() will reach this posture through the existing qcmd integrator.
            env.open_pose = np.asarray(c["raw_fingers"]).copy()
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
            out = args.output / case_name / c["name"] / branch
            result = run(env, pos, rot, np.asarray(c["raw_fingers"]), out)
            result["initial_integration_sha256"] = state_hash
            result["scripted_preshape_before_descent"] = True
            write_json(out / "report.json", result)
            record["branches"].append(dict(branch=branch, **result))
        results.append(record)
        write_json(
            args.output / "report.json", dict(results=results, scope=__doc__, learned_policy=False)
        )


if __name__ == "__main__":
    main()
