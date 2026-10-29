"""Train the full-YCB teacher at 4096 worlds with an explicit, audited Boya prior.

This is the paper-based reconstruction, not the unavailable original environment.
The time/update budgets are run-management choices, not published paper settings.
Diagnostics sample policy boundaries, with an optional per-substep wrist trace;
the task always checks wrist angles at every physics substep. Task snapshots support failure replay;
they do not include the learner/RNN state needed for exact training continuation.
--resume restores the teacher, Adam and cumulative progress into fresh episodes.
--iterations is the cumulative update target; --max-hours 0 removes the session time cap.
"""

import argparse
import json
import os
import signal
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, enable_wrist_trace
from boya_blind_grasp.finger_drive import FingerDrive
from boya_blind_grasp.learning import TeacherPPO
from boya_blind_grasp.robot import MIMIC_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.training_resume import load_training_history
from boya_blind_grasp.warp_task import WarpTask


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {
        "free_gib": free / 2**30,
        "total_gib": total / 2**30,
        "torch_allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
        "torch_reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
        "torch_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "warp_pool_used_gib": wp.get_mempool_used_mem_current(str(device)) / 2**30,
        "warp_pool_high_gib": wp.get_mempool_used_mem_high(str(device)) / 2**30,
    }


def collision_workspace_summary(env):
    from boya_blind_grasp.collision_scratch import scratch_report

    batches = [env.physics.data]
    if env._prepared_reset is not None:
        batches.append(env._prepared_reset.source.physics.data)
    reports = [scratch_report(data) for data in batches]
    unique = {array["ptr"]: array["bytes"] for report in reports
              for array in report["allocations"].values()}
    return {"enabled": os.environ.get("BOYA_COLLISION_SCRATCH") == "1",
            "unique_arrays": len(unique), "unique_bytes": sum(unique.values()),
            "batch_arrays": [report["arrays"] for report in reports],
            "training_and_prepared_share": (len(batches) == 2 and
                getattr(batches[0], "_boya_ccd_scratch", None) is not None and
                batches[0]._boya_ccd_scratch is batches[1]._boya_ccd_scratch)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=2000,
                        help="Cumulative PPO update target, including resumed updates")
    parser.add_argument("--resume", type=Path,
                        help="Teacher checkpoint with matching metrics/outcomes in its directory")
    parser.add_argument("--finger-drive-pilot", action="store_true",
                        help="Explicit limited_velocity_v2 engineering pilot; at most four updates")
    parser.add_argument("--max-hours", type=float, default=4.0,
                        help="This session wall-time cap in hours; 0 disables the time cap")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capture-failure-snapshot", action="store_true")
    parser.add_argument(
        "--palm-ik-reference",
        choices=("measured", "command", "bounded", "command_margin"),
        help="Override the palm reference in the reproduction config",
    )
    parser.add_argument("--prepared-reset-worlds", type=int, default=None,
                        help="Fresh strict reset buffer size; default matches worlds; 0 disables")
    parser.add_argument("--trace-wrist", action="store_true")
    parser.add_argument("--monitor-video", action="store_true",
                        help="Capture small periodic/on-demand actual training clips")
    parser.add_argument("--video-every-updates", type=int, default=25)
    parser.add_argument("--video-seconds", type=float, default=10.)
    parser.add_argument("--video-keep", type=int, default=8)
    args = parser.parse_args()
    if (args.worlds < 1 or args.iterations < 1
            or not np.isfinite(args.max_hours) or args.max_hours < 0):
        parser.error("Positive worlds/iterations and a nonnegative finite time cap required")
    if args.resume and args.finger_drive_pilot:
        parser.error("Formal continuation cannot use the finger drive pilot")
    if args.finger_drive_pilot and args.iterations > 4:
        parser.error("Finger drive pilot permits at most four updates")
    reset_worlds = args.worlds if args.prepared_reset_worlds is None else args.prepared_reset_worlds
    if reset_worlds < 0 or (reset_worlds and reset_worlds < args.worlds):
        parser.error("Prepared reset buffer must be 0 or at least the training world count")
    if args.monitor_video and args.trace_wrist:
        parser.error("Video monitoring and the full force trace use different graph observers")
    if not (1 <= args.video_keep <= 32 and 0 < args.video_seconds <= 15
            and args.video_every_updates >= 1):
        parser.error("Video: 1-32 retained clips, 0-15 seconds, positive update interval")
    args.output.mkdir(parents=True, exist_ok=True)
    # launcher.json/stdout.log may already have been created by the detached launcher.
    if any((args.output / name).exists() for name in ("protocol.json", "metrics.jsonl")):
        raise FileExistsError("Use a fresh run directory, including when passing --resume")
    torch.set_num_threads(2)
    started = time.monotonic()
    stop_requested = False
    env = trainer = None
    last_action = None
    before_step = None
    wrist_trace = None
    recorder = contact_monitor = None
    step_count = 0
    previous_wall_seconds = 0.
    history_metrics, history_outcomes = "", None
    status = {"pid": os.getpid(), "stage": "initializing", "worlds": args.worlds}

    def set_status(stage, **extra):
        status.update(stage=stage, wall_seconds=time.monotonic() - started, **extra)
        write_json(args.output / "status.json", status)
        print(json.dumps(status), flush=True)

    def stop(_number, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    set_status("building_full_object_bank")
    try:
        config = load_config(args.config)
        drive = FingerDrive.from_config(config)
        palm_reference = args.palm_ik_reference or config["task"].get(
            "palm_ik_reference", "measured"
        )
        config["task"]["palm_ik_reference"] = palm_reference
        config["prior"]["path"] = str(args.prior.resolve())
        config["objects"]["ids"] = []
        config["ppo"]["worlds"] = args.worlds
        bank = ObjectBank(args.data_root, config, dataset="ycb")
        write_json(args.output / "configuration.json", config)
        write_json(args.output / "assets.json", bank.metadata)
        protocol = {
            "kind": "full_YCB_recurrent_PPO_teacher",
            "source": "2609.31323v1 paper-based reconstruction",
            "original_paper_environment": False,
            "worlds": args.worlds,
            "object_ids": sorted({v.object_id for v in bank.variants}),
            "object_variants": len(bank.variants),
            "scales": config["objects"]["scales"],
            "data_root": str(args.data_root.resolve()),
            "prior_path": str(args.prior.resolve()),
            "prior_sha256": sha256(args.prior),
            "prior_choice": "expanded Position rank 6, explicitly chosen for this run",
            "beta": config["prior"]["beta"],
            "iterations_cap": args.iterations,
            "finger_drive_pilot": args.finger_drive_pilot,
            "formal_training_accepted": (
                not args.finger_drive_pilot and (not drive.enabled or drive.training_approved)
            ),
            "finger_drive_training_acceptance": drive.training_acceptance or None,
            "wall_hours_cap": args.max_hours or None,
            "resume_checkpoint": str(args.resume.resolve()) if args.resume else None,
            "budget_provenance": "engineering run budget; paper update count unpublished",
            "seed": args.seed,
            "configuration_path": str(args.config.resolve()) if args.config else None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "physics_dt": config["task"]["physics_dt"],
            "policy_dt": config["task"]["physics_dt"] * config["task"]["policy_steps"],
            "diagnostic_scope": (
                "policy boundaries and per-substep angle check; optional wrist trace includes "
                "actual speed, mimic error and forces"
            ),
            "capture_before_each_policy_step": args.capture_failure_snapshot,
            "reset_execution": {
                "implementation": "prepared_reset_v1" if reset_worlds else "immediate_reset",
                "buffer_worlds": reset_worlds,
                "sample_reuse": False,
                "fixed_seed_sequence_matches_immediate_reset": not bool(reset_worlds),
                "strict_acceptance_unchanged": True,
            },
            "palm_ik_reference": palm_reference,
            "arm_reach_mode": config["task"].get("arm_reach_mode", "initial_estimate"),
            "arm_tracking_is_paper_training": False,
            "failure_end": bank.metadata.get("failure_end"),
            "per_substep_wrist_trace": args.trace_wrist,
            "video_monitoring": {
                "enabled": args.monitor_video, "seconds": args.video_seconds,
                "every_updates": args.video_every_updates, "keep": args.video_keep,
                "source": "actual training states; separate rendering without dynamics",
                "contact_metric_scope": "collision-proxy depth at reward boundaries",
                "dashboard_html_sha256": sha256(
                    repository_root() / "assets/dashboard/training.html"
                ),
            },
            "script_sha256": sha256(Path(__file__)),
            "source_sha256": {
                str(path.relative_to(repository_root())): sha256(path)
                for path in sorted((repository_root() / "src/boya_blind_grasp").glob("*.py"))
            },
        }
        write_json(args.output / "protocol.json", protocol)
        set_status("allocating_4096_world_physics", variants=len(bank.variants))
        env = WarpTask(bank, worlds=args.worlds, device=args.device, seed=args.seed,
                       prepared_reset_worlds=reset_worlds)
        set_status("initializing_teacher_and_reset", memory=memory(env.device))
        trainer = TeacherPPO(
            env, seed=args.seed,
            finger_drive_pilot_updates=args.iterations if args.finger_drive_pilot else 0,
        )
        if args.resume:
            set_status("restoring_teacher_optimizer_and_progress")
            continuation = trainer.resume(args.resume)
            history_metrics, history_outcomes, previous_wall_seconds = load_training_history(
                args.resume, asdict(trainer.progress), bank.variants,
            )
            step_count = trainer.progress.transitions // args.worlds
            protocol["continuation"] = continuation
            protocol["remaining_updates_at_start"] = args.iterations - trainer.progress.iterations
            protocol["previous_wall_seconds"] = previous_wall_seconds
            write_json(args.output / "protocol.json", protocol)
            write_json(args.output / "resume.json", continuation)
        if trainer.progress.iterations >= args.iterations:
            raise ValueError("Cumulative update target must exceed the checkpoint update count")
        set_status("teacher_ready", progress=asdict(trainer.progress),
                   remaining_updates=args.iterations - trainer.progress.iterations)
        write_json(args.output / "teacher_initialization.json", trainer.initialization)
        write_json(args.output / "initial_reset_profile.json",
                   env.last_reset_profile or {"implementation": "fixed"})
        if env.support_pose_index is not None:
            # Read-only evidence of actual online draws and a fresh optimizer.
            width = env.support_quaternions.shape[1]
            draws = torch.bincount(
                env.variant_index * width + env.support_pose_index,
                minlength=len(bank.variants) * width).reshape(len(bank.variants), width)
            write_json(args.output / "initial_support_sampling.json", {
                "spawn_orientation": bank.metadata["spawn_orientation"],
                "worlds": env.worlds,
                "variants_observed": int((draws.sum(-1) > 0).sum()),
                "pose_pairs_observed": int((draws > 0).sum()),
                "sample_reuse": False,
                "retry_rejections": int(env.support_pose_rejections.sum()),
                "draws": [{"object_id": v.object_id, "scale": v.scale,
                           "pose_counts": counts[:int(bank.support_pose_counts[i])]}
                          for i, (v, counts) in enumerate(zip(
                              bank.variants, draws.cpu().tolist(), strict=True))],
            })
            torch.save({"variants": env.variant_index.cpu(),
                        "pose_indices": env.support_pose_index.cpu(),
                        "object_pose": env.qpos[:, env.index.object_qpos:
                                                env.index.object_qpos + 7].cpu(),
                        "mass_multiplier": env.mass_multiplier.cpu()},
                       args.output / "initial_support_sampling.pt")
            if not args.resume:
                trainer.save(args.output / "initial_teacher.pt")
        if args.monitor_video:
            from boya_blind_grasp.training_capture import ContactMonitor, TrainingRecorder

            recorder = TrainingRecorder(
                env, args.output, seconds=args.video_seconds,
                every_updates=args.video_every_updates, keep=args.video_keep,
            )
            contact_monitor = ContactMonitor(env)
        if args.trace_wrist:
            set_status("capturing_wrist_diagnostics")
            wrist_trace = enable_wrist_trace(env)
        set_status("starting_full_scale_rollout", memory=memory(env.device))
        wrist_dofs = env.palm_dofs[-2:]
        pairs = [
            (
                int(env.reference.model.joint(c).qposadr[0]),
                int(env.reference.model.joint(p).qposadr[0]),
            )
            for c, p in MIMIC_JOINTS
        ]
        diagnostic_names = (
            "reward_mean",
            "coverage_mean",
            "height_mean_m",
            "hold_fraction",
            "wrist_overrun_max_deg",
            "boundary_wrist_speed_max_rad_s",
            "boundary_mimic_error_max_rad",
            "boundary_constraints_max_per_world",
            "boundary_finger_speed_max_rad_s",
            "boundary_finger_overrun_max_deg",
            "boundary_finger_speed_over_3p14_fraction",
            "boundary_finger_overrun_over_0p5_fraction",
            "score_mean",
            "score_high_fraction",
            "engaged_fraction",
            "lift_phase_fraction",
            "lift_starts_per_policy_step",
            "active_palm_goal_error_max_m",
            "object_estimate_error_max_m",
        )
        guarded_recovery = hasattr(env, "recovery_stage")
        recovery_names = (
            "recovery_free_fraction", "recovery_contact_fraction", "recovery_retreat_fraction",
            "recovery_align_fraction", "recovery_blocked_fraction", "recovery_retries_max",
            "recovery_retreat_starts", "recovery_reapproaches", "recovery_bad_engage_count",
            "recovery_bad_lift_count", "recovery_contact_target_delta_max_m",
            "recovery_retreat_xy_delta_max_m",
        ) if guarded_recovery else ()
        diagnostic_names += recovery_names
        original_step = env.step
        diagnostics = []
        contact_diagnostics = []
        substep_diagnostics = []
        reset_diagnostics = []
        variant_episodes = torch.zeros(len(bank.variants), dtype=torch.long, device=env.device)
        variant_successes = torch.zeros_like(variant_episodes)
        variant_fallen = torch.zeros_like(variant_episodes)
        variant_unreachable = torch.zeros_like(variant_episodes)
        if history_outcomes is not None:
            for counter, key in (
                (variant_episodes, "episodes"), (variant_successes, "successful_episodes"),
                (variant_fallen, "fallen_episodes"), (variant_unreachable, "unreachable_episodes"),
            ):
                counter.copy_(torch.tensor([row[key] for row in history_outcomes],
                                           device=env.device, dtype=torch.long))
            write_json(args.output / "per_variant_training_outcomes.json", history_outcomes)

        from boya_blind_grasp.reward_statistics import RewardStatistics

        # This entrypoint resumes networks/Adam into fresh strictly reset episodes.
        reward_statistics = RewardStatistics(env.worlds, env.device, env.task)

        def monitored_step(action):
            nonlocal step_count, last_action, before_step
            if args.capture_failure_snapshot:
                before_step = TaskSnapshot.capture(env)
            last_action = action.detach().clone()
            if recorder is not None:
                recorder.before_step(trainer.progress, action=action)
            previous_phase = env.phase.clone()
            if guarded_recovery:
                old_stage = env.recovery_stage.clone()
                old_target = env.recovery_target.clone()
                old_retries = env.recovery_retries.clone()
            result = original_step(action)
            if recorder is not None:
                recorder.after_step(trainer.progress)
                contact_diagnostics.append(contact_monitor.sample())
            _, reward, terminated, truncated, info = result
            done = terminated | truncated
            reward_statistics.observe(reward, info, env.physics_steps, done)
            variant_episodes.add_(
                torch.bincount(env.variant_index[done], minlength=len(bank.variants))
            )
            variant_successes.add_(
                torch.bincount(
                    env.variant_index[done & info["success"]], minlength=len(bank.variants)
                )
            )
            if "failure_reason" in info:
                for counter, reason in ((variant_fallen, 1), (variant_unreachable, 2)):
                    counter.add_(torch.bincount(
                        env.variant_index[done & (info["failure_reason"] == reason)],
                        minlength=len(bank.variants)))
            mimic = torch.stack([(env.qpos[:, c] - env.qpos[:, p]).abs().max() for c, p in pairs])
            fingers = env.qpos[:, env.finger_qpos]
            finger_overrun = torch.maximum(
                env.finger_limits[:, 0] - fingers, fingers - env.finger_limits[:, 1]
            ).clamp_min(0)
            finger_speed = env.qvel[:, env.index.finger_dofs].abs()
            recovery_values = ()
            if guarded_recovery:
                stage = env.recovery_stage
                contact_delta = torch.linalg.vector_norm(env.recovery_target - old_target, dim=-1)
                retreat_delta = torch.linalg.vector_norm(
                    env.recovery_target[:, :2] - old_target[:, :2], dim=-1)
                recovery_values = (
                    *[(stage == i).float().mean() for i in range(5)],
                    env.recovery_retries.max().float(),
                    (env.recovery_retries > old_retries).float().sum(),
                    ((old_stage == 3) & (stage == 0)).float().sum(),
                    ((stage >= 2) & env.engaged).float().sum(),
                    ((stage >= 2) & env.phase).float().sum(),
                    contact_delta.masked_fill(~((old_stage == 1) & (stage == 1)), 0).max(),
                    retreat_delta.masked_fill(~((old_stage == 2) & (stage == 2)), 0).max(),
                )
            diagnostic = (
                torch.stack(
                    (
                        reward.mean(),
                        info["coverage"].mean(),
                        info["height"].mean(),
                        info["hold"].mean(),
                        torch.rad2deg(info["wrist_limit_violation_rad"].max()),
                        env.qvel[:, wrist_dofs].abs().max(),
                        mimic.max(),
                        wp.to_torch(env.physics.data.nefc).max().float(),
                        finger_speed.max(),
                        torch.rad2deg(finger_overrun.max()),
                        (finger_speed > 3.14).float().mean(),
                        (finger_overrun > np.deg2rad(0.5)).float().mean(),
                        action[:, -1].mean(),
                        (action[:, -1] > env.task["gamma_high"]).float().mean(),
                        info["engaged"].float().mean(),
                        info["phase"].float().mean(),
                        (~previous_phase & info["phase"]).float().sum(),
                        torch.linalg.vector_norm(env.site_position - env.active_goal, dim=-1).max(),
                        torch.linalg.vector_norm(
                            env.object_position - env.object_estimate, dim=-1).max(),
                        *recovery_values,
                    )
                )
                .cpu()
                .tolist()
            )
            diagnostics.append(diagnostic)
            if guarded_recovery:
                checked = dict(zip(diagnostic_names, diagnostic))
                if (checked["recovery_bad_engage_count"] or checked["recovery_bad_lift_count"]
                        or checked["recovery_contact_target_delta_max_m"] > 1e-6
                        or checked["recovery_retreat_xy_delta_max_m"] > 1e-6):
                    raise RuntimeError("Arm recovery target/engagement invariant failed")
            if wrist_trace is not None:
                substep_diagnostics.append({
                    "wrist_speed_max_rad_s": float(wrist_trace.values[
                        ..., wrist_trace.names.index("velocity_after")
                    ].abs().max()),
                    "mimic_error_max_rad": float(wrist_trace.mimic_error.max()),
                    "constraint_J_nnz_excess": int(wrist_trace.jacobian_nnz_excess),
                })
            step_count += 1
            if step_count <= 2 or step_count % 8 == 0:
                set_status(
                    "collecting",
                    policy_steps=step_count,
                    iteration=trainer.progress.iterations + 1,
                    latest_boundary_diagnostics=dict(zip(diagnostic_names, diagnostic)),
                    memory=memory(env.device),
                )
            return result

        env.step = monitored_step
        original_reset = env.reset

        def monitored_reset(*reset_args, **reset_kwargs):
            set_status("settling_reset", progress=asdict(trainer.progress))
            reset_started = time.monotonic()
            result = original_reset(*reset_args, **reset_kwargs)
            mask = reset_args[0] if reset_args else reset_kwargs.get("mask")
            row = {
                "seconds": time.monotonic() - reset_started,
                "worlds": int(mask.sum()) if mask is not None else env.worlds,
                "profile": env.last_reset_profile or {},
                "policy_steps": step_count,
            }
            reset_diagnostics.append(row)
            with (args.output / "reset_metrics.jsonl").open("a") as reset_log:
                reset_log.write(json.dumps(row) + "\n")
            set_status("collecting", progress=asdict(trainer.progress))
            return result

        env.reset = monitored_reset
        with (args.output / "metrics.jsonl").open("w") as log:
            log.write(history_metrics)
            log.flush()
            for iteration in range(trainer.progress.iterations, args.iterations):
                diagnostics.clear()
                contact_diagnostics.clear()
                substep_diagnostics.clear()
                reset_diagnostics.clear()
                iteration_started = time.monotonic()
                rollout = trainer.collect()
                set_status("updating_PPO", iteration=iteration + 1)
                training = trainer.update(rollout)
                sampled = np.asarray(diagnostics)
                record = {
                    **asdict(trainer.progress),
                    **training,
                    "wall_seconds": previous_wall_seconds + time.monotonic() - started,
                    "session_wall_seconds": time.monotonic() - started,
                    "iteration_seconds": time.monotonic() - iteration_started,
                    "rollout_reward_mean": float(rollout["reward"].mean()),
                    "collision_scratch": collision_workspace_summary(env),
                    **reward_statistics.drain(),
                    "boundary_diagnostics_mean": dict(
                        zip(diagnostic_names, sampled.mean(0).tolist())
                    ),
                    "boundary_diagnostics_max": dict(
                        zip(diagnostic_names, sampled.max(0).tolist())
                    ),
                    "memory": memory(env.device),
                    "lift_starts": int(sampled[:, diagnostic_names.index(
                        "lift_starts_per_policy_step")].sum()),
                    "reset_calls": len(reset_diagnostics),
                    "reset_worlds": sum(row["worlds"] for row in reset_diagnostics),
                    "reset_wall_seconds": sum(row["seconds"] for row in reset_diagnostics),
                    "reset_capture_wall_seconds": sum(
                        row["profile"].get("capture_wall_seconds", 0.)
                        for row in reset_diagnostics),
                    "reset_implementations": sorted({
                        row["profile"].get("implementation", "fixed")
                        for row in reset_diagnostics}),
                }
                if substep_diagnostics:
                    record["substep_diagnostics_max"] = {
                        key: max(row[key] for row in substep_diagnostics)
                        for key in substep_diagnostics[0]
                    }
                if guarded_recovery:
                    record["arm_recovery_totals"] = {
                        key: int(sampled[:, diagnostic_names.index(key)].sum())
                        for key in ("recovery_retreat_starts", "recovery_reapproaches")
                    }
                if contact_diagnostics:
                    record["contact_depth_max_mm"] = {
                        key: max(row[key] for row in contact_diagnostics)
                        for key in contact_diagnostics[0]
                    }
                log.write(json.dumps(record) + "\n")
                log.flush()
                trainer.save(args.output / "latest.pt")
                if (iteration + 1) % 25 == 0:
                    trainer.save(args.output / f"teacher_{iteration + 1:06d}.pt")
                write_json(
                    args.output / "per_variant_training_outcomes.json",
                    [
                        {
                            "object_id": v.object_id,
                            "scale": v.scale,
                            "episodes": int(episodes),
                            "successful_episodes": int(successes),
                            "fallen_episodes": int(fallen),
                            "unreachable_episodes": int(unreachable),
                        }
                        for v, episodes, successes, fallen, unreachable in zip(
                            bank.variants,
                            variant_episodes.cpu().tolist(),
                            variant_successes.cpu().tolist(),
                            variant_fallen.cpu().tolist(),
                            variant_unreachable.cpu().tolist(),
                            strict=True,
                        )
                    ],
                )
                set_status(
                    "checkpoint_saved",
                    progress=asdict(trainer.progress),
                    memory=record["memory"],
                    last_iteration_seconds=record["iteration_seconds"],
                    remaining_updates=args.iterations - trainer.progress.iterations,
                )
                print(json.dumps(record), flush=True)
                del rollout
                if stop_requested or (args.max_hours
                        and time.monotonic() - started >= args.max_hours * 3600):
                    break
        set_status(
            "finished",
            progress=asdict(trainer.progress),
            reason=("stop_requested" if stop_requested else
                    "iterations_cap_reached" if trainer.progress.iterations >= args.iterations
                    else "wall_budget_reached"),
        )
    except BaseException as error:
        failure = {
            "error": str(error),
            "traceback": traceback.format_exc(),
            "stage": status.get("stage"),
            "progress": asdict(trainer.progress) if trainer is not None else None,
        }
        if env is not None:
            failure["policy_steps_completed"] = step_count
            failed_worlds = (env.wrist_violation > 0).nonzero().flatten().cpu().tolist()
            failure["wrist_overrun_worlds"] = [
                {
                    "world": world,
                    "overrun_deg": float(torch.rad2deg(env.wrist_violation[world])),
                    "object_id": env.bank.variants[int(env.variant_index[world])].object_id,
                    "scale": env.bank.variants[int(env.variant_index[world])].scale,
                    "phase": "lift" if bool(env.phase[world]) else "reach",
                    "engaged": bool(env.engaged[world]),
                    "score": float(last_action[world, -1]) if last_action is not None else None,
                    "palm_position": env.site_position[world].detach().cpu().tolist(),
                    "active_palm_goal": env.active_goal[world].detach().cpu().tolist(),
                    "object_position": env.object_position[world].detach().cpu().tolist(),
                }
                for world in failed_worlds
            ]
            np.savez_compressed(
                args.output / "state_after_failure.npz",
                qpos=env.qpos.detach().cpu().numpy(),
                qvel=env.qvel.detach().cpu().numpy(),
                variant_index=env.variant_index.detach().cpu().numpy(),
                wrist_violation=env.wrist_violation.detach().cpu().numpy(),
            )
            if before_step is not None:
                before_step.save(args.output / "before_failure.npz")
            if wrist_trace is not None:
                np.savez_compressed(
                    args.output / "failure_wrist_trace.npz",
                    values=wrist_trace.values.detach().cpu().numpy(),
                    names=np.array(wrist_trace.names),
                    mimic_error=wrist_trace.mimic_error.detach().cpu().numpy(),
                )
            if trainer is not None and last_action is not None:
                np.save(
                    args.output / "last_action.npy", last_action.cpu().numpy(), allow_pickle=False
                )
        write_json(args.output / "failure.json", failure)
        set_status("failed", error=str(error), progress=failure["progress"])
        raise
    finally:
        if recorder is not None and trainer is not None:
            recorder.close(trainer.progress)


if __name__ == "__main__":
    main()
