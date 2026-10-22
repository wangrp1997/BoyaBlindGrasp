"""Long randomized contact and actual PPO validation of the wrist model.

These runs validate numerical operation; they are not a grasp performance study
or an equal-budget comparison of posture priors.
"""

import argparse
import gc
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from run_prior_pilot import OBJECTS

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.learning import TeacherPPO
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def monitor(env, output):
    original = env.step
    record = {"policy_steps": 0, "maximum_overrun_deg": 0.0}

    def step(action):
        snapshot = TaskSnapshot.capture(env)
        try:
            result = original(action)
        except (FloatingPointError, RuntimeError) as exc:
            snapshot.save(output / "before_failure.npz")
            torch.save(action.detach().cpu(), output / "failure_action.pt")
            record.update(
                failure=str(exc),
                maximum_overrun_deg=float(torch.rad2deg(env.wrist_violation.max())),
            )
            (output / "failure.json").write_text(json.dumps(record, indent=2) + "\n")
            raise
        record["policy_steps"] += 1
        record["maximum_overrun_deg"] = max(
            record["maximum_overrun_deg"], float(torch.rad2deg(env.wrist_violation.max()))
        )
        return result

    env.step = step
    return record, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument(
        "--prior", type=Path, default=Path("runs/retargeting_2026-10-22/collision_prior_rank6.npz")
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    results = {}
    cases = (
        ("random_no_prior_seed0", 0, False),
        ("random_position_prior_seed1", 1, True),
        ("ppo_no_prior_seed0", 0, False),
    )
    protocol = {
        "worlds": args.worlds,
        "objects": OBJECTS,
        "scales": [0.8, 1.0, 1.2],
        "training_iterations": args.iterations,
        "prior_sha256": sha256(args.prior),
        "script_sha256": sha256(Path(__file__)),
        "grasp_performance_study": False,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for name, seed, use_prior in cases:
        directory = args.output / name
        directory.mkdir()
        config = load_config()
        config["prior"]["path"] = str(args.prior) if use_prior else ""
        bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[0.8, 1.0, 1.2])
        env = WarpTask(bank, worlds=args.worlds, seed=seed)
        state, original_step = monitor(env, directory)
        if name.startswith("random"):
            env.reset(variant=torch.arange(env.worlds, device=env.device) % len(bank.variants))
            generator = torch.Generator(device=env.device).manual_seed(seed + 1000)
            completed, successes = 0, 0
            for i in range(math.ceil(config["task"]["episode_seconds"] / env.policy_dt)):
                logits = torch.randn(
                    (env.worlds, 17), generator=generator, device=env.device
                ) * math.exp(-0.5)
                _, _, terminated, truncated, info = env.step(
                    decode_action(logits, env.finger_limits)
                )
                completed += int((terminated | truncated).sum())
                successes += int((info["success"] & (terminated | truncated)).sum())
                if (i + 1) % 32 == 0 or bool(truncated.all()):
                    print(name, i + 1, json.dumps(state), flush=True)
            results[name] = {
                **state,
                "completed_episodes": completed,
                "successes": successes,
                "physics_steps_per_world": int(env.physics_steps.min()),
                "wrist_constraints": bank.metadata["wrist_constraints"],
            }
        else:
            trainer = TeacherPPO(env, allow_no_prior=True, seed=seed)
            with (directory / "metrics.jsonl").open("w") as log:
                for _ in range(args.iterations):
                    rollout = trainer.collect()
                    metrics = trainer.update(rollout)
                    result = {**asdict(trainer.progress), **metrics, **state}
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                    print(name, json.dumps(result), flush=True)
                    trainer.save(directory / "latest.pt")
            results[name] = {
                **state,
                "progress": asdict(trainer.progress),
                "wrist_constraints": bank.metadata["wrist_constraints"],
                "checkpoint_sha256": sha256(directory / "latest.pt"),
            }
            del trainer
        env.step = original_step
        (directory / "result.json").write_text(json.dumps(results[name], indent=2) + "\n")
        (args.output / "summary.json").write_text(
            json.dumps({"protocol": protocol, "results": results}, indent=2) + "\n"
        )
        del env, bank, original_step
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
