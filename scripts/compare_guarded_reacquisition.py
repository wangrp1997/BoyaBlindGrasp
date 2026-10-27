"""Paired actual closed-finger acquisition with/without contact-latched recovery.

No new grasp pose/orientation, source geometry or physics. Both branches start
from identical full integration/model/task state and RNG and receive the same
precomputed hand commands. Normal failure resets run; comparisons report each
world's initial episode only. This is not learned grasp evaluation or training.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.arm_recovery import initial_state
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import task_arrays
from boya_blind_grasp.robot import FINGER_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=12.012)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actions", choices=("closed", "noise"), default="closed")
    parser.add_argument("--nominal", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1:
        parser.error("Positive duration and repeat count required")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    for rel in [
        "src/boya_blind_grasp/arm_recovery.py",
        "src/boya_blind_grasp/task.py",
        "src/boya_blind_grasp/warp_task.py",
        "src/boya_blind_grasp/arm_reaching.py",
        "src/boya_blind_grasp/episode_failure_device.py",
        __file__,
    ]:
        source_path = Path(rel).resolve()
        rel = source_path.relative_to(repository_root())
        target = out / "source_at_run" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        source_hashes[str(rel)] = sha256(source_path)
    torch.set_num_threads(2)
    configs = {
        "tracked": load_config("configs/near_tracked_reach_candidate.toml"),
        "guarded": load_config("configs/guarded_reacquire_candidate.toml"),
    }
    for c in configs.values():
        c["prior"]["path"] = str(args.prior.resolve())
    ids = ["011_banana", "004_sugar_box", "013_apple", "025_mug", "072-b_toy_airplane"]
    banks = {k: ObjectBank(args.data_root, c, object_ids=ids) for k, c in configs.items()}
    worlds = len(banks["tracked"].variants) * args.repeats
    envs = {
        k: WarpTask(b, worlds=worlds, evaluation=True, seed=args.seed) for k, b in banks.items()
    }
    variants = torch.arange(worlds, device=envs["tracked"].device) % len(banks["tracked"].variants)
    for env in envs.values():
        env.reset(variant=variants, randomize=not args.nominal)
    source, dest = envs["tracked"], envs["guarded"]
    target_arrays = task_arrays(dest)
    for key, value in task_arrays(source).items():
        if key in target_arrays:
            target_arrays[key].copy_(value)
    dest.generator.set_state(source.generator.get_state())
    for key, value in initial_state(
        dest.object_estimate.cpu().numpy(), dest.reach_position.cpu().numpy()
    ).items():
        getattr(dest, "recovery_" + key).copy_(torch.as_tensor(value, device=dest.device))
    assert torch.equal(source.qpos, dest.qpos) and torch.equal(source.qvel, dest.qvel)
    for key in source.model_fields:
        assert torch.equal(source.model_fields[key], dest.model_fields[key])
    assert torch.equal(source.generator.get_state(), dest.generator.get_state())
    for name in ("tracked", "guarded"):
        np.savez_compressed(
            out / f"{name}_initial.npz",
            **{k: v.cpu().numpy() for k, v in task_arrays(envs[name]).items()},
        )
    steps = round(args.seconds / source.policy_dt)
    rng = np.random.default_rng(args.seed)
    if args.actions == "closed":
        profile = json.loads(Path("configs/cpu_grasp_baseline.json").read_text())
        raw = np.array([profile["grasp_fingers"][name] for name in FINGER_JOINTS])
        actions = np.broadcast_to(np.r_[raw, 0.0], (steps, worlds, 17)).copy()
    else:
        limits = source.finger_limits.cpu().numpy()
        raw = np.tanh(rng.normal(0.0, 0.7, (steps, worlds, 16)))
        actions = np.zeros((steps, worlds, 17))
        actions[:, :, :16] = (limits[:, 0] + limits[:, 1]) / 2 + raw * np.diff(limits)[:, 0] / 2
    report = {
        "scope": __doc__,
        "worlds": worlds,
        "variants": len(banks["tracked"].variants),
        "randomized": not args.nominal,
        "actions": args.actions,
        "same_initial_integration_model_rng": True,
        "identical_raw_hand_commands": True,
        "score": 0,
        "external_object_impulses": False,
        "grasp_pose_planner_changed": False,
        "initial_configurations": configs,
        "prior_sha256": sha256(args.prior),
        "results": {},
        "source_sha256": source_hashes,
        "source_frozen_before_environment_creation": True,
    }
    np.save(out / "actions.npy", actions)
    for name, env in envs.items():
        initial = env.object_position.clone()
        active = torch.ones(worlds, dtype=torch.bool, device=env.device)
        records = []
        failure = None
        for step in range(steps):
            action = torch.tensor(actions[step], dtype=torch.float32, device=env.device)
            try:
                _, _, terminated, truncated, info = env.step(action)
            except Exception as error:
                failure = repr(error)
                break
            d = env.physics.data
            count = int(wp.to_torch(d.nacon)[0])
            contacts = torch.zeros(worlds, dtype=torch.int32, device=env.device)
            g = wp.to_torch(d.contact.geom)[:count].long()
            body = wp.to_torch(env.physics.model.geom_bodyid)
            valid = (g >= 0).all(-1)
            b = body[g.clamp_min(0)].long()
            hands = torch.zeros(env.reference.model.nbody, dtype=torch.bool, device=env.device)
            hands[list(env.index.contact_bodies)] = True
            is_contact = (
                valid
                & (wp.to_torch(d.contact.dist)[:count] <= 0)
                & (
                    ((b[:, 0] == env.index.object_body) & hands[b[:, 1]])
                    | ((b[:, 1] == env.index.object_body) & hands[b[:, 0]])
                )
            )
            contacts.scatter_add_(
                0, wp.to_torch(d.contact.worldid)[:count].long(), is_contact.int()
            )
            record = {
                "time": np.array((step + 1) * env.policy_dt),
                "qpos": env.qpos.cpu().numpy().copy(),
                "qvel": env.qvel.cpu().numpy().copy(),
                "palm": env.site_position.cpu().numpy().copy(),
                "object": env.object_position.cpu().numpy().copy(),
                "target": env.reach_position.cpu().numpy().copy(),
                "engaged": env.engaged.cpu().numpy().copy(),
                "elapsed": env.elapsed.cpu().numpy().copy(),
                "phase": env.phase.cpu().numpy().copy(),
                "success": env.success.cpu().numpy().copy(),
                "rest_height": env.rest_height.cpu().numpy().copy(),
                "variant_index": env.variant_index.cpu().numpy().copy(),
                "active_goal": env.active_goal.cpu().numpy().copy(),
                "object_estimate": env.object_estimate.cpu().numpy().copy(),
                "action_score": actions[step, :, -1].copy(),
                "contact_count": contacts.cpu().numpy(),
                "wrist_overrun": env.wrist_violation.cpu().numpy(),
                "initial_episode": active.cpu().numpy().copy(),
                "terminated": terminated.cpu().numpy(),
                "stage": (
                    env.recovery_stage.cpu().numpy().copy()
                    if name == "guarded"
                    else np.full(worlds, -1)
                ),
                "retries": (
                    env.recovery_retries.cpu().numpy().copy()
                    if name == "guarded"
                    else np.zeros(worlds, dtype=int)
                ),
            }
            records.append(record)
            if step % 32 == 31:
                print(
                    json.dumps(
                        {
                            "branch": name,
                            "step": step + 1,
                            "initial_episodes_active": int(active.sum()),
                        }
                    ),
                    flush=True,
                )
            if bool(
                torch.count_nonzero(
                    env.applied_force[:, env.index.object_dof : env.index.object_dof + 6]
                )
            ):
                raise AssertionError("No object applied force allowed")
            if bool(torch.count_nonzero(wp.to_torch(d.xfrc_applied))):
                raise AssertionError("No external body force allowed")
            done = terminated | truncated
            active &= ~done
            if bool(done.any()):
                # Ordinary explicit reset, never a continuation teleport. Only initial
                # episodes count below; subsequent reset frames remain identifiable.
                env.reset(done, variant=variants, randomize=False)
        if not records:
            raise RuntimeError(f"No frames for {name}: {failure}")
        arrays = {k: np.array([r[k] for r in records]) for k in records[0]}
        np.savez_compressed(out / f"{name}.npz", **arrays)
        rows = []
        for w in range(worlds):
            mask = arrays["initial_episode"][:, w]
            obj = arrays["object"][mask, w]
            drifts = np.linalg.norm(obj[:, :2] - initial[w, :2].cpu().numpy(), axis=1)
            stage = arrays["stage"][mask, w]
            rows.append(
                {
                    "world": w,
                    "object_id": env.bank.variants[int(variants[w])].object_id,
                    "scale": env.bank.variants[int(variants[w])].scale,
                    "initial_episode_samples": int(mask.sum()),
                    "maximum_horizontal_displacement_mm": float(drifts.max() * 1000),
                    "final_horizontal_displacement_mm": float(drifts[-1] * 1000),
                    "initial_episode_failed": bool(arrays["terminated"][mask, w].any()),
                    "contact_boundary_samples": int((arrays["contact_count"][mask, w] > 0).sum()),
                    "stages_seen": np.unique(stage).tolist(),
                    "retries": int(arrays["retries"][mask, w].max()),
                }
            )
        report["results"][name] = {
            "steps": len(records),
            "failure": failure,
            "rows": rows,
            "wrist_overrun_max_deg": float(np.rad2deg(arrays["wrist_overrun"]).max()),
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "branch": name,
                    "failure": failure,
                    "steps": len(records),
                    "failed_initial_episodes": sum(r["initial_episode_failed"] for r in rows),
                    "median_max_drift_mm": float(
                        np.median([r["maximum_horizontal_displacement_mm"] for r in rows])
                    ),
                    "retried_worlds": sum(r["retries"] > 0 for r in rows),
                }
            ),
            flush=True,
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
