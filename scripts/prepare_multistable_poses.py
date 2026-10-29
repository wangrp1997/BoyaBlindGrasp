"""Prepare multiple table-stable poses from full SO(3) proposals, offline only.

The production reset/physics implementation is reused without editing it. Each
candidate runs ordinary gravity/contact dynamics and must pass the unchanged
2 s / 0.5 mm / 0.5 degree window. A longer preparation wait is allowed. Failed
proposals are recorded and omitted from this candidate library, never omitted
from the object distribution. The library is not yet a production task mode.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def support_direction(quaternion):
    """Object-frame table-up direction, invariant to world yaw and q sign."""
    w, x, y, z = quaternion
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/lift_reward_no_disturbance_formal.toml")
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--axis-proposals", action="store_true",
                        help="Also test five flips of the reference support pose")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maximum-seconds", type=float, default=12.0)
    parser.add_argument("--minimum-seconds", type=float, default=4.0)
    parser.add_argument("--cluster-degrees", type=float, default=10.0)
    args = parser.parse_args()
    if args.trials < 1 or not 2 <= args.minimum_seconds <= args.maximum_seconds:
        parser.error("Positive trials and 2 <= minimum <= maximum seconds required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()
    config = load_config(args.config)
    original = json.loads(json.dumps(config))
    config["task"]["settle_seconds"] = args.minimum_seconds
    config["task"]["settle_max_seconds"] = args.maximum_seconds
    config["prior"]["path"] = str(
        (repository_root() / "runs/prior_coverage_20261023/position_rank6.npz").resolve()
    )
    bank = ObjectBank(args.data_root, config, object_ids=args.objects)
    env = WarpTask(bank, worlds=len(bank.variants), seed=args.seed, prepared_reset_worlds=0)
    variant = torch.arange(env.worlds, device=env.device)
    rng = np.random.default_rng(args.seed)
    # The existing baseline is retained as a candidate, never used to discard an object.
    baseline = bank.support_quaternions.copy()
    accepted, failures, trial_stats = [], [], []
    groups = [[] for _ in bank.variants]
    (args.output / "original_configuration.json").write_text(json.dumps(original, indent=2) + "\n")
    (args.output / "preparation_configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "assets.json").write_text(json.dumps(bank.metadata, indent=2) + "\n")
    shutil.copy2(__file__, args.output / "script_at_run.py")
    proposal_sets = [("baseline", baseline.copy())]
    if args.axis_proposals:
        # Five other box-face directions, composed in world coordinates. These
        # are proposals only: stability must still be established by dynamics.
        for label, axis, angle in (
            ("flip_x_180", 0, np.pi),
            ("tilt_x_90", 0, np.pi / 2),
            ("tilt_x_minus90", 0, -np.pi / 2),
            ("tilt_y_90", 1, np.pi / 2),
            ("tilt_y_minus90", 1, -np.pi / 2),
        ):
            left = np.zeros(4)
            left[0] = np.cos(angle / 2)
            left[axis + 1] = np.sin(angle / 2)
            w, vector = baseline[:, :1], baseline[:, 1:]
            composed = np.concatenate((
                left[0] * w - np.sum(left[1:] * vector, axis=1, keepdims=True),
                left[0] * vector + w * left[1:] + np.cross(left[1:], vector),
            ), axis=1)
            proposal_sets.append((label, composed))
    # Isotropic normal points on S3 induce uniform rotations on SO(3).
    proposal_sets.extend(
        ("uniform_SO3", rng.normal(size=(env.worlds, 4))) for _ in range(args.trials)
    )
    for trial, (proposal_name, proposals) in enumerate(proposal_sets):
        proposals /= np.linalg.norm(proposals, axis=1, keepdims=True)
        env.support_quaternions.copy_(env.tensor(proposals))
        began = time.monotonic()
        try:
            env.reset(variant=variant, randomize=False)
        except ResetNotSettledError:
            # Production reset still raises. Offline selection reads the strict
            # graph's acceptance mask/snapshots before considering a proposal.
            pass
        graph = env._reset_graph
        passed = (~graph.remaining).cpu().numpy()
        qpos = graph.accepted["qpos"].cpu().numpy()
        qvel = graph.accepted["qvel"].cpu().numpy()
        waits = env.settling_steps.cpu().numpy() * config["task"]["physics_dt"]
        assert np.isfinite(qpos[passed]).all() and np.isfinite(qvel[passed]).all()
        trial_rows = []
        for world, item in enumerate(bank.variants):
            row = {
                "trial": trial,
                "proposal": proposal_name,
                "object_id": item.object_id,
                "scale": item.scale,
                "world": world,
                "proposal_quaternion_wxyz": proposals[world].tolist(),
                "accepted": bool(passed[world]),
                "wait_s": float(waits[world]),
            }
            if not passed[world]:
                failures.append(row)
                trial_rows.append(row)
                continue
            pose = qpos[world, env.index.object_qpos : env.index.object_qpos + 7].astype(float)
            quat = pose[3:] / np.linalg.norm(pose[3:])
            direction = support_direction(quat)
            angles = [
                np.rad2deg(np.arccos(np.clip(direction @ prior["support_direction_object"], -1, 1)))
                for prior in groups[world]
            ]
            row.update(
                pose_wxyz=pose.tolist(),
                quaternion_wxyz=quat.tolist(),
                support_direction_object=direction.tolist(),
                final_velocity=qvel[
                    world, env.index.object_dof : env.index.object_dof + 6
                ].tolist(),
                source_mesh_sha256=item.source_sha256,
                source_frame_center=item.source_center.tolist(),
                new_support_cluster=bool(not angles or min(angles) > args.cluster_degrees),
            )
            accepted.append(row)
            trial_rows.append(row)
            if row["new_support_cluster"]:
                groups[world].append(row)
        (args.output / f"trial_{trial:03d}.json").write_text(
            json.dumps(trial_rows, indent=2) + "\n"
        )
        np.savez_compressed(
            args.output / f"trial_{trial:03d}_accepted.npz",
            accepted=passed,
            attempt_end_qpos=env.qpos.cpu().numpy(),
            attempt_end_qvel=env.qvel.cpu().numpy(),
            qpos=qpos,
            qvel=qvel,
            proposal_quaternions=proposals,
            settling_steps=env.settling_steps.cpu().numpy(),
        )
        summary = {
            "trial": trial,
            "proposal": proposal_name,
            "accepted": int(passed.sum()),
            "failed": int((~passed).sum()),
            "support_clusters": sum(map(len, groups)),
            "wall_seconds": time.monotonic() - began,
        }
        trial_stats.append(summary)
        report = {
            "scope": __doc__,
            "seed": args.seed,
            "trials_so3_requested": args.trials,
            "baseline_trial_included": True,
            "axis_proposals_included": args.axis_proposals,
            "worlds": env.worlds,
            "models": len({v.object_id for v in bank.variants}),
            "physics_dt": config["task"]["physics_dt"],
            "strict_window_s": config["task"]["settle_pose_window_seconds"],
            "position_tolerance_m": config["task"]["settle_position_tolerance"],
            "rotation_tolerance_rad": config["task"]["settle_rotation_tolerance"],
            "preparation_minimum_seconds": args.minimum_seconds,
            "preparation_maximum_seconds": args.maximum_seconds,
            "cluster_degrees": args.cluster_degrees,
            "trial_stats": trial_stats,
            "accepted_proposals": len(accepted),
            "failed_proposals": len(failures),
            "variants_with_multiple_clusters": sum(len(g) > 1 for g in groups),
            "variants_without_any_cluster": sum(not g for g in groups),
            "wall_seconds": time.monotonic() - started,
        }
        catalog = {
            "mode": "verified_support_pose_pool_candidate_v1",
            "production_compatible": False,
            "object_frame": "mesh_com_v1",
            "collision_proxy_manifest_sha256": bank.metadata.get("collision_proxy_manifest_sha256"),
            "source_config_sha256": sha256(args.config),
            "generator_sha256": sha256(__file__),
            "entries": [
                {
                    "object_id": v.object_id,
                    "scale": v.scale,
                    "source_mesh_sha256": v.source_sha256,
                    "source_frame_center": v.source_center.tolist(),
                    "poses": groups[i],
                }
                for i, v in enumerate(bank.variants)
            ],
            "limitations": [
                "Nominal model on Warp; randomized training acceptance not yet run.",
                "Object-frame up-direction clusters do not account for exact geometric symmetries.",
                "Stable final orientations are not uniform SO(3), unlike the proposals.",
                "Offline candidate only; running teacher unchanged.",
            ],
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    print(json.dumps({"complete": True, **report}), flush=True)


if __name__ == "__main__":
    main()
