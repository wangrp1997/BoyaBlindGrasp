"""Isolate pre-contact golf-ball motion using paired, single-world Warp runs.

The four branches share complete initial physics/task/model/RNG state. Only
arm approach versus holding the home command and the existing velocity
perturbation probability differ. No learning, altered contact physics, object
state clipping, or continuous hand-pose constraint is used.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


class BallTrace:
    """Record every 0.5 ms step, including native solver contact forces."""

    def __init__(self, env):
        steps = env.task["policy_steps"]
        self.qpos = torch.zeros((steps, env.qpos.shape[1]), device=env.device)
        self.qvel = torch.zeros((steps, env.qvel.shape[1]), device=env.device)
        self.before = torch.zeros((1, 3), device=env.device)
        self.velocity_before = torch.zeros((steps, 3), device=env.device)
        self.palm = torch.zeros((steps, 3), device=env.device)
        self.count = torch.zeros((steps, 2), device=env.device)
        self.force = torch.zeros((steps, 2), device=env.device)
        self.minimum_contact_distance = torch.zeros(steps, device=env.device)
        d = env.physics.data
        self.ids = torch.arange(d.contact.dist.shape[0], dtype=torch.int32, device=env.device)
        self.spatial_force = wp.zeros(
            shape=d.contact.dist.shape[0], dtype=wp.spatial_vector, device=env.physics.device
        )
        self.hand = torch.zeros(env.reference.model.nbody, dtype=torch.bool, device=env.device)
        self.hand[list(env.index.contact_bodies)] = True
        self.object_dof = env.index.object_dof

    def begin(self, env, _velocity):
        self.before.copy_(env.qvel[:, self.object_dof : self.object_dof + 3])

    def end(self, env, substep):
        d = env.physics.data
        env.physics.mw.contact_force(
            env.physics.model, d, wp.from_torch(self.ids), False, self.spatial_force
        )
        geoms = wp.to_torch(d.contact.geom).long()
        active = self.ids < wp.to_torch(d.nacon)[0]
        active &= (geoms >= 0).all(-1)
        bodies = wp.to_torch(env.physics.model.geom_bodyid)[
            geoms.clamp(0, env.reference.model.ngeom - 1)
        ].long()
        object_body = env.index.object_body
        pair = active & (
            ((bodies[:, 0] == object_body) & self.hand[bodies[:, 1]])
            | ((bodies[:, 1] == object_body) & self.hand[bodies[:, 0]])
        )
        object_pair = active & (bodies == object_body).any(-1)
        distance = wp.to_torch(d.contact.dist)
        force = wp.to_torch(self.spatial_force)[:, 0].abs()
        self.qpos[substep].copy_(env.qpos[0])
        self.qvel[substep].copy_(env.qvel[0])
        self.velocity_before[substep].copy_(self.before[0])
        self.palm[substep].copy_(env.site_position[0])
        self.count[substep, 0].copy_(pair.sum())
        self.count[substep, 1].copy_((pair & (distance <= 0)).sum())
        self.force[substep, 0].copy_(force.masked_fill(~pair, 0).sum())
        self.force[substep, 1].copy_(force.masked_fill(~object_pair, 0).sum())
        self.minimum_contact_distance[substep].copy_(distance.masked_fill(~pair, 1e6).min())

    def export(self):
        return {
            k: getattr(self, k).cpu().numpy().copy()
            for k in (
                "qpos",
                "qvel",
                "velocity_before",
                "palm",
                "count",
                "force",
                "minimum_contact_distance",
            )
        }


def geometric_gap(model, data, qpos, hand_geoms, object_geoms):
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return min(
        mujoco.mj_geomDistance(model, data, int(a), int(b), 2.0, None)
        for a in hand_geoms
        for b in object_geoms
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/lift_reward_formal.toml"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--prior", type=Path, default=Path("runs/prior_coverage_20261023/position_rank6.npz")
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.08)
    args = parser.parse_args()
    if not 0 < args.seconds <= 10.08:
        parser.error("Single-episode diagnostic duration must be in (0, 10.08]")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    bank = ObjectBank(args.data_root, config, object_ids=["058_golf_ball"], scales=[1.2])
    env = WarpTask(bank, worlds=1, seed=args.seed)
    env.reset(variant=torch.zeros(1, dtype=torch.long, device=env.device), randomize=False)
    snapshot = TaskSnapshot.capture(env)
    snapshot.save(args.output / "initial_snapshot.npz")
    trace = BallTrace(env)
    env.wrist_trace = trace
    original_velocity = env.palm_velocity
    stationary_velocity = torch.zeros_like(env.palm_command)
    original_randomization = env.randomization.copy()
    cpu_model = env.reference.model
    cpu_data = mujoco.MjData(cpu_model)
    hand_geoms = np.where(
        np.isin(cpu_model.geom_bodyid, env.index.contact_bodies) & (cpu_model.geom_contype != 0)
    )[0]
    object_geoms = np.where(
        (cpu_model.geom_bodyid == env.index.object_body) & (cpu_model.geom_contype != 0)
    )[0]
    initial_qpos = env.qpos[0].cpu().numpy().copy()
    initial_position = initial_qpos[env.index.object_qpos : env.index.object_qpos + 3].copy()
    initial_gap = geometric_gap(cpu_model, cpu_data, initial_qpos, hand_geoms, object_geoms)
    action = torch.cat(
        (env.open_pose.reshape(1, 16).clone(), torch.zeros((1, 1), device=env.device)), -1
    )
    report = {
        "scope": __doc__,
        "object_id": "058_golf_ball",
        "scale": 1.2,
        "backend": "WarpTask",
        "worlds": 1,
        "seed": args.seed,
        "initial_state": "fresh strict nominal reset, not original recorded-world replay",
        "same_full_initial_state_rng": True,
        "physics_configuration_unchanged": True,
        "source_config": str(args.config),
        "source_config_sha256": sha256(args.config),
        "initial_hand_object_gap_m": initial_gap,
        "normal_probability": original_randomization["disturbance_probability"],
        "normal_velocity_parameter_m_s": original_randomization["disturbance_velocity"],
        "physics_dt": env.task["physics_dt"],
        "policy_dt": env.policy_dt,
        "joint_action": "same open-pose target through existing PCA and speed limits, score 0",
        "branches": {},
    }
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "assets.json").write_text(json.dumps(bank.metadata, indent=2) + "\n")
    for rel in [
        Path(__file__).resolve().relative_to(repository_root()),
        Path("src/boya_blind_grasp/warp_task.py"),
        args.config,
    ]:
        source = repository_root() / rel
        target = args.output / "source_at_run" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name, approach, disturb in [
        ("far_off", False, False),
        ("approach_off", True, False),
        ("far_on", False, True),
        ("approach_on", True, True),
    ]:
        snapshot.restore(env)
        assert torch.equal(env.qpos, snapshot.values["task.qpos"])
        env.randomization = {
            **original_randomization,
            "disturbance_probability": original_randomization["disturbance_probability"]
            if disturb
            else 0.0,
        }
        env.palm_velocity = original_velocity if approach else lambda _goal: stationary_velocity
        env.physics_graph = None
        records, boundaries, kicks = [], [], []
        contacts_so_far = 0
        branch_started = time.monotonic()
        for step in range(int(np.ceil(args.seconds / env.policy_dt - 1e-9))):
            pre_qpos = env.qpos[0].cpu().numpy().copy()
            pre_velocity = (
                env.qvel[0, env.index.object_dof : env.index.object_dof + 3].cpu().numpy()
            )
            gap = geometric_gap(cpu_model, cpu_data, pre_qpos, hand_geoms, object_geoms)
            _, _, terminated, truncated, _ = env.step(action)
            record = trace.export()
            jump = record["velocity_before"][0] - pre_velocity
            if np.linalg.norm(jump) > 1e-7:
                kicks.append(
                    {
                        "time_s": step * env.policy_dt,
                        "delta_velocity_m_s": jump.tolist(),
                        "hand_object_gap_m": gap,
                        "hand_contact_rows_before_event": contacts_so_far,
                    }
                )
            if not disturb and np.linalg.norm(jump) > 1e-7:
                raise AssertionError(
                    "Unexpected object velocity overwrite in no-disturbance branch"
                )
            record["time"] = (
                step * env.task["policy_steps"] + np.arange(1, env.task["policy_steps"] + 1)
            ) * env.task["physics_dt"]
            records.append(record)
            contacts_so_far += int(record["count"][:, 0].sum())
            boundaries.append(
                {
                    "time_s": step * env.policy_dt,
                    "hand_object_gap_m": gap,
                    "jump_m_s": jump.tolist(),
                    "phase": bool(env.phase[0]),
                    "success": bool(env.success[0]),
                }
            )
            if step % 30 == 29:
                print(
                    json.dumps(
                        {
                            "branch": name,
                            "steps": step + 1,
                            "kicks": len(kicks),
                            "contact_rows": contacts_so_far,
                        }
                    ),
                    flush=True,
                )
            if bool((terminated | truncated).any()):
                break
        arrays = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
        for key in ("qpos", "qvel", "velocity_before", "force"):
            assert np.isfinite(arrays[key]).all(), key
        np.savez_compressed(args.output / f"{name}.npz", **arrays)
        position = arrays["qpos"][:, env.index.object_qpos : env.index.object_qpos + 3]
        drift = np.linalg.norm(position[:, :2] - initial_position[:2], axis=1)
        motion = np.where(drift > 0.001)[0]
        contact = np.where(arrays["count"][:, 0] > 0)[0]
        first_contact = float(arrays["time"][contact[0]]) if len(contact) else None
        first_motion = float(arrays["time"][motion[0]]) if len(motion) else None
        pre_contact = arrays["time"] < first_contact if first_contact else np.ones(len(drift), bool)
        summary = {
            "approach": approach,
            "disturbance_enabled": disturb,
            "seconds": float(arrays["time"][-1]),
            "wall_seconds": time.monotonic() - branch_started,
            "first_xy_motion_over_1mm_s": first_motion,
            "first_hand_contact_s": first_contact,
            "kicks": kicks,
            "maximum_xy_drift_mm": float(drift.max() * 1000),
            "maximum_pre_contact_xy_drift_mm": float(drift[pre_contact].max() * 1000),
            "final_xy_drift_mm": float(drift[-1] * 1000),
            "max_hand_normal_force_n": float(arrays["force"][:, 0].max()),
            "max_all_object_normal_force_n": float(arrays["force"][:, 1].max()),
            "hand_contact_rows": int(arrays["count"][:, 0].sum()),
            "wrist_overrun_deg": float(torch.rad2deg(env.wrist_violation.max())),
        }
        report["branches"][name] = summary
        (args.output / f"{name}_boundaries.json").write_text(
            json.dumps(boundaries, indent=2) + "\n"
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"branch_complete": name, **summary}), flush=True)
    report["wall_seconds"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"complete": True, "output": str(args.output), "wall_seconds": report["wall_seconds"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
