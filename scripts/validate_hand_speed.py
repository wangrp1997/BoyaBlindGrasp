"""Measure actual finger speeds at every substep after a conservative command change.

This is a scripted control diagnostic, not PPO or a learned grasp evaluation.
Object velocity disturbances are disabled only in this diagnostic. Original
physics, forces, constraints and ordinary episode resets are retained.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


class HandTrace:
    def __init__(self, env):
        self.index = 0
        self.dofs = env.tensor(env.index.finger_dofs, dtype=torch.long)
        shape = (env.task["policy_steps"], env.worlds)
        self.fields = {
            "command_velocity": torch.empty((*shape, 16), device=env.device),
            **{
                name: torch.empty((*shape, env.qvel.shape[-1]), device=env.device)
                for name in ("qvel", "qfrc_actuator", "qfrc_constraint", "qfrc_passive",
                             "qfrc_applied")
            },
        }

    def begin(self, env, velocity):
        self.fields["command_velocity"][self.index].copy_(env.finger_velocity)

    def end(self, env, substep):
        for name, target in self.fields.items():
            if name != "command_velocity":
                target[substep].copy_(wp.to_torch(getattr(env.physics.data, name)))
        self.index = (substep + 1) % env.task["policy_steps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/guarded_reacquire_candidate.toml")
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=237)
    parser.add_argument("--seconds", type=float, default=12.012)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    config["randomization"]["disturbance_probability"] = 0.0
    torch.set_num_threads(2)
    bank = ObjectBank(args.data_root, config)
    env = WarpTask(bank, worlds=args.worlds, seed=args.seed)
    variants = torch.arange(args.worlds, device=env.device) % len(bank.variants)
    env.reset(variant=variants, randomize=True)
    trace = HandTrace(env)
    env.wrist_trace = trace
    env.physics_graph = None

    def write(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")

    write("configuration.json", config)
    write("assets.json", bank.metadata)
    sources = {}
    source_paths = [repository_root() / rel for rel in (
        "scripts/validate_hand_speed.py",
        "src/boya_blind_grasp/warp_task.py",
        "src/boya_blind_grasp/control.py",
        "src/boya_blind_grasp/task.py",
        "src/boya_blind_grasp/finger_drive.py",
    )]
    source_paths.append(args.config.resolve())
    for path in source_paths:
        try:
            rel = str(path.relative_to(repository_root()))
        except ValueError:
            rel = "configuration_input.toml"
        target = args.output / "source_at_run" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[rel] = sha256(path)
    world_max = torch.zeros(args.worlds, device=env.device)
    count_over = samples = resets = 0
    command_peak = peak_speed = wrist_overrun = 0.0
    peak = None
    steps = int(np.ceil(args.seconds / env.policy_dt))
    for step in range(steps):
        action = torch.zeros((args.worlds, 17), device=env.device)
        target = torch.tensor(env.reference.open_pose, device=env.device)
        if 2.016 <= step * env.policy_dt < 6.048 or step * env.policy_dt >= 8.064:
            target = target.clone()
            for j, name in enumerate(FINGER_JOINTS):
                if name.endswith(("J3", "J2", "J1")):
                    target[j] = 0.9
        action[:, :16] = target
        _, _, terminated, truncated, _ = env.step(action)
        speeds = trace.fields["qvel"][:, :, trace.dofs].abs()
        command_peak = max(command_peak, float(trace.fields["command_velocity"].abs().max()))
        assert bool(
            (
                trace.fields["command_velocity"].abs()
                <= config["task"]["finger_speed"] * env.speed_multiplier[None, :, None] + 1e-5
            ).all()
        )
        world_max = torch.maximum(world_max, speeds.amax((0, 2)))
        count_over += int((speeds > 3.14).sum())
        samples += speeds.numel()
        wrist_overrun = max(wrist_overrun, float(torch.rad2deg(env.wrist_violation.max())))
        value, flat = speeds.flatten().max(0)
        if float(value) > peak_speed:
            peak_speed = float(value)
            substep, world, joint = np.unravel_index(int(flat), speeds.shape)
            dof = int(trace.dofs[joint])
            variant = bank.variants[int(env.variant_index[world])]
            peak = {
                "world": int(world),
                "object_id": variant.object_id,
                "scale": variant.scale,
                "joint": FINGER_JOINTS[joint],
                "speed_rad_s": peak_speed,
                "time_s": step * env.policy_dt + (substep + 1) * env.task["physics_dt"],
                "command_velocity_rad_s": float(
                    trace.fields["command_velocity"][substep, world, joint]
                ),
                **{
                    name: float(trace.fields[name][substep, world, dof])
                    for name in ("qfrc_actuator", "qfrc_constraint", "qfrc_passive",
                                 "qfrc_applied")
                },
                "object_linear_speed_m_s": float(
                    torch.linalg.vector_norm(
                        trace.fields["qvel"][
                            substep, world, env.index.object_dof : env.index.object_dof + 3
                        ]
                    )
                ),
            }
            np.savez_compressed(
                args.output / "peak_policy_step.npz",
                **{key: a[:, world].cpu().numpy() for key, a in trace.fields.items()},
            )
        done = terminated | truncated
        resets += int(done.sum())
        if bool(done.any()) and step + 1 < steps:
            env.reset(done, variant=variants, randomize=True)
    report = {
        "kind": "scripted_substep_hand_speed_diagnostic",
        "trained_policy": False,
        "configuration_path": str(args.config),
        "finger_drive": bank.metadata.get("finger_drive"),
        "source_sha256": sources,
        "worlds": args.worlds,
        "variants_covered": len(set(variants.cpu().tolist())),
        "seconds": steps * env.policy_dt,
        "physics_dt": env.task["physics_dt"],
        "external_object_disturbances": False,
        "score": 0,
        "command_speed_max_rad_s": command_peak,
        "actual_peak": peak,
        "joint_substep_samples": samples,
        "joint_substep_samples_over_3p14": count_over,
        "joint_substep_fraction_over_3p14": count_over / samples,
        "worlds_over_3p14": int((world_max > 3.14).sum()),
        "per_world_max_rad_s": world_max.cpu().tolist(),
        "wrist_overrun_max_deg": wrist_overrun,
        "ordinary_episode_resets": resets,
        "actual_state_clipped": False,
        "interpretation": (
            "3.14 is a ROS description reference, not a proven physical instantaneous "
            "hard limit. Constraint torque combines contacts, limits and coupling. "
            "Drive parameters are frozen in configuration.json and assets.json; "
            "the diagnostic adds no further controller or inertia changes."
        ),
    }
    write("report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_world_max_rad_s"}, indent=2))


if __name__ == "__main__":
    main()
