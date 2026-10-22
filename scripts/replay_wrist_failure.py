"""Replay saved actual actor actions while varying numerical wrist stops only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from run_prior_pilot import OBJECTS

from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.robot import WRIST_JOINTS
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failure", type=Path, required=True)
    parser.add_argument("--timeconstant", type=float, default=0.004)
    parser.add_argument("--margin-deg", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = np.load(args.failure / "failure_states.npz", allow_pickle=False)
    failure = json.loads((args.failure / "failure.json").read_text())
    config = load_config()
    if failure["mode"] == "candidate":
        config["prior"]["path"] = failure["configuration"]["prior"]["path"]
    bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[1.0])
    joints = [bank.model.joint(n).id for n in WRIST_JOINTS]
    bank.model.jnt_solref[joints] = [args.timeconstant, 1.0]
    bank.model.jnt_margin[joints] = np.deg2rad(args.margin_deg)
    bank.metadata["wrist_constraints"] = {
        **bank.metadata["wrist_constraints"],
        "solref": [args.timeconstant, 1.0],
        "margin_rad": float(np.deg2rad(args.margin_deg)),
    }
    torch.set_num_threads(2)
    env = WarpTask(bank, worlds=data["actions"].shape[1], seed=failure["seed"])
    env.reset()
    preflight = decode_action(torch.zeros((env.worlds, 17), device=env.device), env.finger_limits)
    env.step(preflight)
    env.reset()
    initial_difference = float(np.max(np.abs(env.qpos.cpu().numpy() - data["initial_qpos"])))
    maximum = 0.0
    reason = None
    steps = 0
    for action in data["actions"]:
        try:
            env.step(torch.tensor(action, device=env.device))
        except (FloatingPointError, RuntimeError) as exc:
            reason = str(exc)
        maximum = max(maximum, float(torch.rad2deg(env.wrist_violation.max())))
        steps += 1
        if reason:
            break
    result = {
        "timeconstant": args.timeconstant,
        "margin_deg": args.margin_deg,
        "steps": steps,
        "source_steps": len(data["actions"]),
        "initial_max_qpos_difference": initial_difference,
        "maximum_wrist_overrun_deg": maximum,
        "failure": reason,
        "hardware_ranges_changed": False,
        "qpos_clipped": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
