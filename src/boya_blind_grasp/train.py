"""Train the paper's teacher/student, or run an explicitly separate task diagnostic."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .learning import CPUVectorTask, OnlineDAgger, TeacherPPO, load_checkpoint, run_training
from .networks import Student, Teacher, decode_action
from .robot import FINGER_JOINTS, repository_root
from .task import ObjectBank, load_config


def make_environment(args, evaluation=False):
    config = load_config(args.config)
    for arg, key in (
        ("rollout_steps", "rollout_steps"),
        ("sequence_length", "sequence_length"),
        ("epochs", "epochs"),
        ("minibatch_worlds", "minibatch_worlds"),
    ):
        value = getattr(args, arg, None)
        if value is not None:
            config["ppo"][key] = value
    if args.kind == "student" and args.rollout_steps is not None:
        config["dagger"]["rollout_steps"] = args.rollout_steps
    if args.prior:
        config["prior"]["path"] = str(args.prior)
    scales = (
        args.scales if args.scales is not None else ([1.0] if args.dataset == "graspxl" else None)
    )
    bank = ObjectBank(
        args.data_root, config, object_ids=args.objects, scales=scales, dataset=args.dataset
    )
    if args.backend == "warp":
        from .warp_task import WarpTask

        return WarpTask(
            bank, worlds=args.worlds, device=args.device, seed=args.seed, evaluation=evaluation
        )
    return CPUVectorTask(bank, worlds=args.worlds, seed=args.seed, evaluation=evaluation)


@torch.no_grad()
def evaluate(env, checkpoint_path, episodes, output):
    if episodes < 1:
        raise ValueError("Positive evaluation episode count required")
    checkpoint = load_checkpoint(checkpoint_path, env, require_same_assets=False)
    if checkpoint["kind"] == "teacher":
        policy = Teacher(len(env.index.contact_bodies)).to(env.device)
    else:
        policy = Student().to(env.device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    ah = torch.zeros((1, env.worlds, 256), device=env.device)
    ch = torch.zeros_like(ah)
    observation = env.reset(randomize=False)
    times = torch.zeros(env.worlds, device=env.device)
    records = []
    for _ in range(int(np.ceil(30 / 0.084)) * int(np.ceil(episodes / env.worlds))):
        if checkpoint["kind"] == "teacher":
            raw, _, ah, ch = policy(
                observation["teacher"][:, None], observation["critic"][:, None], ah, ch
            )
            raw = raw[:, 0]
        else:
            raw = policy(observation["student"])
        following, _, terminated, truncated, info = env.step(decode_action(raw, env.finger_limits))
        times += 0.084
        completed = terminated | truncated | info["success"]
        if bool(completed.any()):
            for world in completed.nonzero().flatten().cpu().tolist():
                if len(records) >= episodes:
                    break
                variant_index = (
                    int(env.variant_index[world])
                    if hasattr(env, "variant_index")
                    else env.envs[world].variant_index
                )
                variant = env.bank.variants[variant_index]
                records.append(
                    {
                        "episode": len(records),
                        "world": world,
                        "object_id": variant.object_id,
                        "scale": variant.scale,
                        "success": bool(info["success"][world]),
                        "attempts": int(info["attempts"][world]),
                        "seconds_to_success_or_timeout": min(float(times[world]), 30.0),
                    }
                )
                if "failure_reason" in info:
                    reason = int(info["failure_reason"][world])
                    records[-1]["end_reason"] = ("success" if info["success"][world]
                                                   else {0: "time_limit", 1: "fallen",
                                                         2: "unreachable"}[reason])
                    records[-1]["episode_seconds"] = min(float(times[world]), 30.)
            if len(records) >= episodes:
                break
            ah *= (~completed)[None, :, None]
            ch *= (~completed)[None, :, None]
            times.masked_fill_(completed, 0)
            observation = env.reset(completed, randomize=False)
        else:
            observation = following
    report = {
        "kind": "independent_policy_evaluation",
        "policy": checkpoint["kind"],
        "policy_training_progress": checkpoint["progress"],
        "teacher_training_progress": checkpoint.get("teacher_progress", checkpoint["progress"]),
        "episodes": records,
        "success_rate": sum(e["success"] for e in records) / len(records),
        "window_seconds": 30,
        "goal_tolerance_m": 0.1,
        "continuous_hold_seconds": 2,
        "assets": env.bank.metadata,
        "configuration": env.config,
        "prior": checkpoint["prior"]["mode"],
        "backend": type(env).__name__,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    return {
        key: value
        for key, value in report.items()
        if key not in ("episodes", "configuration", "assets")
    }


@torch.no_grad()
def task_smoke(env, seconds, output):
    obs = env.reset(randomize=False)
    maximum_coverage = 0.0
    started = time.monotonic()
    # This is a timed diagnostic action, not a learned teacher or student.
    fingers = np.zeros(16)
    fingers[:2] = 0.15
    for i, name in enumerate(FINGER_JOINTS):
        if name.endswith(("J3", "J2", "J1")):
            fingers[i] = 0.45
    action = torch.zeros((env.worlds, 17), device=env.device)
    action[:, :16] = torch.tensor(fingers, device=env.device)
    for step in range(int(np.ceil(seconds / 0.084))):
        action[:, -1] = 0.8 if 3 <= step * 0.084 < 6 else 0
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated | truncated
        if not all(bool(torch.isfinite(value).all()) for value in (*obs.values(), reward)):
            raise FloatingPointError("Non-finite task diagnostic")
        if "coverage" in info:
            maximum_coverage = max(maximum_coverage, float(info["coverage"].max()))
        if bool(done.any()) and (step + 1) * 0.084 < seconds:
            obs = env.reset(done, randomize=False)
    report = {
        "kind": "scripted_task_diagnostic",
        "trained_policy": False,
        "worlds": env.worlds,
        "simulation_seconds": (step + 1) * 0.084,
        "maximum_inner_contact_links": maximum_coverage,
        "finite": True,
        "wall_seconds_including_compilation": time.monotonic() - started,
        "observation_shapes": {key: list(value.shape) for key, value in obs.items()},
        "assets": env.bank.metadata,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "task_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("teacher", "student", "evaluate", "task-smoke"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, default=repository_root() / "datasets")
    parser.add_argument("--dataset", choices=("ycb", "graspxl"), default="ycb")
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--scales", nargs="+", type=float)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--backend", choices=("warp", "cpu"), default="warp")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--minibatch-worlds", type=int)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--no-prior-ablation", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds < 1 or args.seconds <= 0:
        parser.error("Positive world count and duration required")
    if args.kind in ("student", "evaluate") and args.checkpoint is None:
        parser.error("--checkpoint is required")
    if args.kind in ("teacher", "student") and args.dataset != "ycb":
        parser.error("Paper training uses YCB; GraspXL is held out for evaluation")
    if args.kind == "evaluate":
        # Restore the exact preprocessing prior used to train this policy.
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if saved["prior"]["mode"] != "no_pca_ablation" and args.prior is None:
            parser.error("--prior must match the checkpoint's retargeted PCA")
    env = make_environment(args, evaluation=args.kind in ("evaluate", "task-smoke"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "configuration.json").write_text(json.dumps(env.config, indent=2) + "\n")
    (args.output / "assets.json").write_text(json.dumps(env.bank.metadata, indent=2) + "\n")
    if args.kind == "teacher":
        trainer = TeacherPPO(env, allow_no_prior=args.no_prior_ablation, seed=args.seed)
        result = run_training(trainer, args.iterations, args.output)
    elif args.kind == "student":
        trainer = OnlineDAgger(env, args.checkpoint, seed=args.seed)
        result = run_training(trainer, args.iterations, args.output)
    elif args.kind == "evaluate":
        result = evaluate(env, args.checkpoint, args.episodes, args.output)
    else:
        result = task_smoke(env, args.seconds, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
