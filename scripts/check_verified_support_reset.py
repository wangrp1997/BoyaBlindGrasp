"""Check every configured object/scale through the real CPU reset path."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/verified_support.toml"))
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    config = load_config(args.config)
    if args.prior:
        config["prior"]["path"] = str(args.prior.resolve())
    bank = ObjectBank(args.data_root, config)
    env = PaperTaskEnv(bank, evaluation=True)
    started = time.monotonic()
    report = {"scope": __doc__, "configuration": config, "assets": bank.metadata,
              "script_sha256": sha256(__file__), "results": [],
              "limitations": ["Nominal mass/gains and yaw zero; not randomized CPU coverage.",
                              "No policy, grasp sequence or training."]}
    for index, variant in enumerate(bank.variants):
        row = {"object_id": variant.object_id, "scale": variant.scale}
        try:
            env.reset(variant=index, randomize=False)
            row.update(passed=True, wait_s=env.settling_steps * config["task"]["physics_dt"],
                       pose_wxyz=env.data.qpos[-7:].tolist(),
                       velocity=env.data.qvel[-6:].tolist(),
                       goal_from_actual_settled_position=bool(np.array_equal(
                           env.object_estimate, env.data.xpos[env.index.object_body])))
        except ResetNotSettledError as error:
            row.update(passed=False, error=str(error))
        report["results"].append(row)
        if not row["passed"] or (index + 1) % 25 == 0:
            print(json.dumps({"checked": index + 1, **row}), flush=True)
    report.update(passed=sum(row["passed"] for row in report["results"]),
                  failed=sum(not row["passed"] for row in report["results"]),
                  wall_seconds=time.monotonic() - started)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "failed", "wall_seconds")}),
          flush=True)


if __name__ == "__main__":
    main()
