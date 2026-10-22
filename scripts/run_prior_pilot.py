"""Equal-budget, two-seed teacher pilots with an experimental prior and no prior.

This is an early learning comparison on four objects, not the paper benchmark.
Actual decoded actor targets and actual full-qpos boundary states are audited
separately. Static target intersections are not presented as physical penetration.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.learning import TeacherPPO
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.retargeting import BoyaHandGeometry
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.train import evaluate
from boya_blind_grasp.warp_task import WarpTask

OBJECTS = ["004_sugar_box", "006_mustard_bottle", "013_apple", "025_mug"]


def depths(geometry, postures=None, full_states=None):
    values = []
    iterable = postures if postures is not None else full_states
    for pose in iterable:
        if postures is not None:
            geometry.forward(pose)
        else:
            geometry.data.qpos[:] = pose
            mujoco.mj_kinematics(geometry.model, geometry.data)
            mujoco.mj_comPos(geometry.model, geometry.data)
        values.append(geometry.self_penetration()[0])
    return {
        "samples": len(values),
        "over_2mm": sum(v > 0.002 for v in values),
        "max_m": float(np.max(values)),
        "p95_m": float(np.quantile(values, 0.95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--evaluation-episodes", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.worlds < 1 or args.iterations < 1 or args.evaluation_episodes < 1:
        raise ValueError("Positive worlds, iterations and evaluation episodes required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory; existing experiment evidence is preserved")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    geometry = BoyaHandGeometry()
    summaries = []
    protocol = {
        "kind": "early teacher prior pilot",
        "worlds": args.worlds,
        "iterations": args.iterations,
        "rollout_steps": 32,
        "seeds": args.seeds,
        "transitions_per_run": args.worlds * 32 * args.iterations,
        "objects": OBJECTS,
        "scales": [1.0],
        "beta": 0.5,
        "prior_sha256": sha256(args.prior),
        "script_sha256": sha256(Path(__file__)),
        "formal_prior": False,
        "paper_benchmark": False,
        "boundary_state_checks_are_not_continuous_physical_checks": True,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for seed in args.seeds:
        order = ("no_prior", "candidate") if seed % 2 == 0 else ("candidate", "no_prior")
        for mode in order:
            run = args.output / f"{mode}_seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            config = load_config()
            config["prior"]["path"] = str(args.prior) if mode == "candidate" else ""
            bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[1.0])
            started = time.monotonic()
            env = WarpTask(bank, worlds=args.worlds, device=args.device, seed=seed)
            trainer = TeacherPPO(env, allow_no_prior=mode == "no_prior", seed=seed)
            preflight = decode_action(
                torch.zeros((args.worlds, 17), device=env.device), env.finger_limits
            )
            expected = preflight[:, :16].cpu().numpy()
            if env.prior:
                expected = env.prior.project(expected)
            expected = np.clip(expected, *geometry.limits.T)
            env.step(preflight)
            np.testing.assert_allclose(env.active_target.cpu().numpy(), expected, atol=5e-7)
            # Restore a fresh recurrent episode after the preprocessing check.
            trainer.observation = env.reset()
            action_history = []
            initial_qpos = env.qpos.cpu().numpy().copy()
            original_step = env.step

            def monitored_step(action, env=env, trainer=trainer):
                action_history.append(action.detach().cpu().numpy().copy())
                try:
                    return original_step(action)
                except (FloatingPointError, RuntimeError) as exc:
                    failure = {
                        "mode": mode,
                        "seed": seed,
                        "message": str(exc),
                        "progress": asdict(trainer.progress),
                        "policy_steps_attempted": len(action_history),
                        "wrist_violation_deg": float(torch.rad2deg(env.wrist_violation.max())),
                        "configuration": env.config,
                    }
                    (run / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                    np.savez_compressed(
                        run / "failure_states.npz",
                        actions=np.array(action_history),
                        initial_qpos=initial_qpos,
                        qpos=env.qpos.cpu().numpy(),
                        qvel=env.qvel.cpu().numpy(),
                        wrist_violation=env.wrist_violation.cpu().numpy(),
                    )
                    raise

            env.step = monitored_step
            samples = []
            with (run / "metrics.jsonl").open("w") as log:
                for iteration in range(args.iterations):
                    rollout = trainer.collect()
                    metrics = trainer.update(rollout)
                    record = {
                        **asdict(trainer.progress),
                        **metrics,
                        "seed": seed,
                        "mode": mode,
                        "wall_seconds": time.monotonic() - started,
                    }
                    if iteration in (0, args.iterations - 1):
                        raw = rollout["action"].reshape(-1, 17)
                        indices = torch.linspace(
                            0, len(raw) - 1, min(128, len(raw)), device=env.device
                        ).long()
                        decoded = (
                            decode_action(raw[indices], env.finger_limits)[:, :16].cpu().numpy()
                        )
                        mixed = env.prior.project(decoded) if env.prior else decoded
                        final = np.clip(mixed, *geometry.limits.T)
                        record["target_kinematics"] = depths(geometry, postures=final)
                        record["actual_qpos_boundary"] = depths(
                            geometry, full_states=env.qpos.cpu().numpy()
                        )
                        samples.append(
                            {
                                "iteration": iteration,
                                "decoded_targets": decoded,
                                "final_targets": final,
                                "full_qpos": env.qpos.cpu().numpy(),
                            }
                        )
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps(record), flush=True)
                    trainer.save(run / "latest.pt")
            env.step = original_step
            del monitored_step
            np.savez_compressed(
                run / "sampled_states.npz",
                decoded_targets=np.stack([s["decoded_targets"] for s in samples]),
                final_targets=np.stack([s["final_targets"] for s in samples]),
                full_qpos=np.stack([s["full_qpos"] for s in samples]),
            )
            training_progress = asdict(trainer.progress)
            evaluation = WarpTask(
                bank,
                worlds=min(args.worlds, args.evaluation_episodes),
                device=args.device,
                seed=100 + seed,
                evaluation=True,
            )
            evaluated = evaluate(
                evaluation, run / "latest.pt", args.evaluation_episodes, run / "evaluation"
            )
            result = {
                "mode": mode,
                "seed": seed,
                "progress": training_progress,
                "evaluation": evaluated,
                "wall_seconds_including_evaluation": time.monotonic() - started,
                "checkpoint_sha256": sha256(run / "latest.pt"),
                "preprocessing_cpu_gpu_match": True,
            }
            (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            summaries.append(result)
            (args.output / "summary.json").write_text(
                json.dumps({"protocol": protocol, "runs": summaries}, indent=2) + "\n"
            )
            del trainer, env, evaluation, bank
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
