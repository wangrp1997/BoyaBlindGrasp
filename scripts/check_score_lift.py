"""Paired frozen-teacher score interventions; diagnostics, never training labels.

All branches restore the same complete Warp task state and RNG. The 16 finger
outputs remain closed-loop deterministic teacher outputs; only the sent score is
replaced. Finger outputs can diverge after physical trajectories diverge.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, task_arrays
from boya_blind_grasp.learning import load_checkpoint
from boya_blind_grasp.networks import Teacher, decode_action
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--objects", nargs="+", default=["004_sugar_box", "013_apple", "025_mug"])
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.output.exists():
        raise ValueError("Positive duration and a new output directory are required")
    args.output.mkdir(parents=True)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    shutil.copy2(args.config, args.output / "configuration_at_run.toml")
    torch.set_num_threads(2)
    started = time.monotonic()
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    if args.seconds > config["task"]["evaluation_seconds"]:
        raise ValueError("Diagnostic duration must fit inside the original evaluation horizon")
    bank = ObjectBank(args.data_root, config, object_ids=args.objects, scales=[1.])
    env = WarpTask(bank, worlds=len(bank.variants), evaluation=True)
    checkpoint = load_checkpoint(args.checkpoint, env, require_same_assets=False)
    if checkpoint["kind"] != "teacher":
        raise ValueError("This diagnostic requires a teacher checkpoint")
    policy = Teacher(len(env.index.contact_bodies)).to(env.device).eval()
    policy.load_state_dict(checkpoint["model"])
    env.reset(variant=torch.arange(env.worlds, device=env.device), randomize=False)
    initial = TaskSnapshot.capture(env)
    initial.save(args.output / "initial_state.npz")
    steps = math.ceil(args.seconds / env.policy_dt)
    report = {
        "scope": __doc__, "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_progress": checkpoint["progress"], "configuration_sha256": sha256(args.config),
        "prior_sha256": sha256(args.prior), "script_sha256": sha256(__file__),
        "configuration": config, "fingerprint": bank.fingerprint,
        "gamma_low": env.task["gamma_low"], "gamma_high": env.task["gamma_high"],
        "engage_distance_m": env.task["engage_distance"],
        "engage_definition": ("latched proximity to initial estimated object center; "
                              "not grasp proof"),
        "learned_policy_evaluation": False, "training_changed": False,
        "randomized": False, "object_scale": 1., "policy_dt": env.policy_dt,
        "trajectory_sampling": "policy boundaries only; no per-substep peak claim",
        "branches": {},
    }
    columns = ("time", "score_predicted", "score_sent", "engaged_before", "engaged_after",
               "phase_lift", "attempts", "palm_z", "object_z", "object_lift",
               "coverage", "hold", "success", "palm_lift_target_distance",
               "palm_object_estimate_distance", "any_contact_links")
    with torch.inference_mode():
        for mode in ("teacher", "score_zero", "score_one", "high_then_low"):
            initial.restore(env)
            for key, value in initial.values.items():
                # TaskSnapshot.restore already validates identity/layout; confirm actual
                # episode state and RNG are identical before intervention as well.
                if key in ("data.qpos", "data.qvel", "task.phase", "task.engaged"):
                    torch.testing.assert_close(task_arrays(env)[key], value, atol=0, rtol=0)
            assert torch.equal(env.generator.get_state(), initial.generator)
            observation = env.observations()
            ah = torch.zeros((1, env.worlds, 256), device=env.device)
            ch = torch.zeros_like(ah)
            records, positions, velocities, actions = [], [], [], []
            initial_palm = env.site_position.clone()
            initial_height = env.object_position[:, 2].clone()
            phase_mismatches = 0
            for step in range(steps):
                raw, _, ah, ch = policy(observation["teacher"][:, None],
                                        observation["critic"][:, None], ah, ch)
                action = decode_action(raw[:, 0], env.finger_limits)
                predicted = action[:, -1].clone()
                if mode != "teacher":
                    action[:, -1] = (1. if mode == "score_one" else
                                     float(step < steps // 2) if mode == "high_then_low" else 0.)
                engaged_before = env.engaged.clone()
                previous_phase = env.phase.clone()
                expected = torch.where(
                    engaged_before & (action[:, -1] > env.task["gamma_high"]), True,
                    torch.where(engaged_before & (action[:, -1] < env.task["gamma_low"]),
                                False, previous_phase))
                observation, _, terminated, truncated, info = env.step(action)
                phase_mismatches += int((expected != env.phase).sum())
                values = (
                    env.elapsed, predicted, action[:, -1], engaged_before, env.engaged,
                    env.phase, env.attempts, env.site_position[:, 2], env.object_position[:, 2],
                    env.object_position[:, 2] - initial_height, info["coverage"], info["hold"],
                    env.success, torch.linalg.vector_norm(env.site_position - env.lift_position,
                                                        dim=-1),
                    torch.linalg.vector_norm(env.site_position - env.object_estimate, dim=-1),
                    observation["teacher"][:, :len(env.index.contact_bodies)].sum(-1))
                records.append(torch.stack([value.float() for value in values], -1).cpu().numpy())
                positions.append(env.qpos.cpu().numpy().copy())
                velocities.append(env.qvel.cpu().numpy().copy())
                actions.append(action.cpu().numpy().copy())
                if bool((terminated | truncated).any()):
                    raise RuntimeError("Unexpected episode end within short diagnostic")
            trace = np.asarray(records)
            np.savez_compressed(args.output / f"{mode}.npz", trace=trace, columns=columns,
                                qpos=positions, qvel=velocities, action=actions,
                                initial_palm=initial_palm.cpu().numpy(),
                                initial_object_height=initial_height.cpu().numpy())
            rows = []
            for world, variant in enumerate(bank.variants):
                series = {name: trace[:, world, i] for i, name in enumerate(columns)}
                def first(name):
                    indices = np.flatnonzero(series[name])
                    return float(series["time"][indices[0]]) if len(indices) else None
                lifts = series["phase_lift"].astype(bool)
                drops = np.flatnonzero(lifts[:-1] & ~lifts[1:]) + 1
                rows.append({
                    "world": world, "object_id": variant.object_id, "scale": variant.scale,
                    "engage_first_observed_seconds": first("engaged_after"),
                    "lift_first_observed_seconds": first("phase_lift"),
                    "return_to_reach_seconds": (float(series["time"][drops[0]])
                                                if len(drops) else None),
                    "score_predicted_min": float(series["score_predicted"].min()),
                    "score_predicted_max": float(series["score_predicted"].max()),
                    "score_predicted_max_after_engage": (
                        float(series["score_predicted"][series["engaged_before"] > 0].max())
                        if np.any(series["engaged_before"]) else None),
                    "attempts": int(series["attempts"][-1]),
                    "peak_palm_z_m": float(series["palm_z"].max()),
                    "peak_object_lift_m": float(series["object_lift"].max()),
                    "max_coverage": float(series["coverage"].max()),
                    "minimum_palm_to_lift_goal_m": float(series["palm_lift_target_distance"].min()),
                    "success": bool(series["success"].any()),
                })
            report["branches"][mode] = {"phase_rule_mismatches": phase_mismatches,
                                         "worlds": rows}
            report["wall_seconds"] = time.monotonic() - started
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"mode": mode, "phase_rule_mismatches": phase_mismatches,
                              "worlds": rows}), flush=True)
            assert phase_mismatches == 0, "Actual phase differs from engage/score rule"
    mujoco_model, _ = env.snapshot(0)
    mujoco.mj_saveModel(mujoco_model, str(args.output / "world0.mjb"), None)
    print(json.dumps({"wall_seconds": report["wall_seconds"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
