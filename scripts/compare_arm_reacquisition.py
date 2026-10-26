"""Same-state CPU continuations after one documented physical velocity impulse.

Constant open-finger/low-score commands isolate arm reacquisition. This is not
a learned policy, a grasp-success test, or a change to the running PPO job.
"""

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def restore_cpu(source, destination):
    """Copy integration, command, history and RNG state between identical physical models."""
    mujoco.mj_copyData(destination.data, destination.model, source.data)
    for name, value in vars(source).items():
        if isinstance(value, np.ndarray):
            setattr(destination, name, value.copy())
        elif name in ("elapsed", "physics_steps", "hold_steps", "success", "engaged",
                      "attempts", "rest_height", "reset_ready", "variant_index",
                      "mass_multiplier", "gain_multiplier", "speed_multiplier"):
            setattr(destination, name, copy.deepcopy(value))
    destination.finger_target = copy.deepcopy(source.finger_target)
    destination.history = copy.deepcopy(source.history)
    destination.fsm = copy.deepcopy(source.fsm)
    destination.rng.bit_generator.state = copy.deepcopy(source.rng.bit_generator.state)
    destination.reach_offset_world = source.object_estimate - source.reach_position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["013_apple:1.0", "065-g_cups:0.8",
                                                    "029_plate:1.2"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    cases = [(text.split(":")[0], float(text.split(":")[1])) for text in args.cases]
    ids, scales = sorted({o for o, _ in cases}), sorted({s for _, s in cases})
    bank = ObjectBank(args.data_root, config, object_ids=ids, scales=scales)
    branches = {}
    for mode in ("initial_estimate", "tracked_estimate_v1"):
        selected = copy.deepcopy(config)
        selected["task"]["arm_reach_mode"] = mode
        branches[mode] = ObjectBank(args.data_root, selected, object_ids=ids, scales=scales)
    rows = []
    for object_id, scale in cases:
        variant = next(i for i, v in enumerate(bank.variants)
                       if v.object_id == object_id and v.scale == scale)
        common = PaperTaskEnv(bank, seed=0, evaluation=True)
        common.reset(variant=variant, randomize=False)
        action = np.r_[common.open_pose, 0.]
        for _ in range(30):
            common.step(action)
        for mode, target_bank in branches.items():
            env = PaperTaskEnv(target_bank, seed=0, evaluation=True)
            env.reset(variant=variant, randomize=False)
            restore_cpu(common, env)
            np.testing.assert_array_equal(env.data.qpos, common.data.qpos)
            np.testing.assert_array_equal(env.data.qvel, common.data.qvel)
            before = env.data.xpos[env.index.object_body].copy()
            # A single diagnostic impulse emulates a push; subsequent poses follow dynamics.
            env.data.qvel[env.index.object_dof + 1] += 1.1
            samples, failure = [], None
            try:
                for _ in range(60):
                    _, _, _, _, info = env.step(action)
                    actual = env.data.xpos[env.index.object_body].copy()
                    palm = env.data.site_xpos[env.index.palm_site].copy()
                    samples.append({
                        "qpos": env.data.qpos.copy(), "qvel": env.data.qvel.copy(),
                        "time": env.elapsed, "palm": palm, "object": actual,
                        "reach_target": env.reach_position.copy(),
                        "actual_reach_error": np.linalg.norm(
                            palm - (actual - env.reach_offset_world)),
                        "wrist_overrun_deg": np.rad2deg(info["wrist_limit_violation_rad"]),
                    })
            except Exception as error:
                failure = repr(error)
            stem = f"{object_id}_{scale:g}_{mode}"
            if samples:
                np.savez_compressed(args.output / f"{stem}.npz",
                                    **{k: np.asarray([r[k] for r in samples]) for k in samples[0]})
            row = {"object_id": object_id, "scale": scale, "mode": mode,
                   "completed_seconds": len(samples) * env.policy_dt, "failure": failure,
                   "final_actual_reach_error_mm": (
                       float(samples[-1]["actual_reach_error"] * 1000) if samples else None),
                   "object_displacement_mm": (
                       float(np.linalg.norm(samples[-1]["object"] - before) * 1000)
                       if samples else None),
                   "wrist_overrun_max_deg": max((float(r["wrist_overrun_deg"])
                                                  for r in samples), default=None)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = {"scope": __doc__, "results": rows, "impulse_delta_v": [0., 1.1, 0.],
              "initial_common_seconds": 30 * .084, "continuation_seconds": 60 * .084,
              "same_preimpulse_qpos_qvel_verified": True,
              "actuation": "constant open-finger target / score zero; production PCA retained",
              "physics": config["simulation"], "physics_dt": config["task"]["physics_dt"],
              "configuration_path": str(args.config), "script_sha256": sha256(Path(__file__)),
              "claim": "arm target reacquisition only, not learned grasp or force-closure success"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
