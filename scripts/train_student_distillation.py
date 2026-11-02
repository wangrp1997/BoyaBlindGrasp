"""Train one member of the paired full-YCB online DAgger experiment.

The engineering budget is a cumulative update count, not a published author
budget. --resume preserves student/Adam/replay/progress into fresh strict resets.
No reward, physics, hand/arm control or teacher checkpoint is modified.
"""

import argparse
import copy
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.finger_drive import FingerDrive
from boya_blind_grasp.reward_statistics import RewardStatistics
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.student_distillation import (
    StudentDAgger,
    durable_json,
    file_sha256,
    read_student_checkpoint,
)
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.training_capture import ContactMonitor, TrainingRecorder
from boya_blind_grasp.warp_task import WarpTask


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {"free_gib": free / 2**30, "total_gib": total / 2**30,
            "torch_allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
            "torch_reserved_gib": torch.cuda.memory_reserved(device) / 2**30}


def append_record(path, record):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def reconcile_metrics(path, checkpoint):
    """Checkpoint commits first. Preserve orphaned/bad rows before repairing logs."""
    path = Path(path)
    iteration = checkpoint["progress"]["iterations"]
    rows, orphaned = [], []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
            if row["iterations"] <= iteration:
                rows.append(row)
            else:
                orphaned.append(line)
        except (ValueError, KeyError, TypeError):
            orphaned.append(line)
    indices = [row["iterations"] for row in rows]
    if indices == list(range(1, iteration)):
        rows.append(checkpoint["extra"]["last_record"])
    elif indices != list(range(1, iteration + 1)):
        raise ValueError("Cannot safely reconcile student checkpoint and metric history")
    if rows[-1] != checkpoint["extra"]["last_record"]:
        raise ValueError("Last committed student metrics differ from checkpoint")
    if orphaned:
        backup = path.with_name(f"metrics_orphaned_{time.time_ns()}.jsonl")
        backup.write_text("\n".join(orphaned) + "\n")
    temporary = path.with_suffix(".repair.tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("proprio", "fingertip_force", "force_only"),
                        required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--force-scale-n", type=float, default=10.)
    parser.add_argument("--monitor-video", action="store_true")
    parser.add_argument("--video-every-updates", type=int, default=10)
    args = parser.parse_args()
    if args.worlds < 1 or args.iterations < 1:
        parser.error("Positive worlds and cumulative iteration count required")
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = (args.output / "training.lock").open("w")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not args.resume and any((args.output / name).exists() for name in
                               ("protocol.json", "metrics.jsonl", "latest.pt")):
        raise FileExistsError("Use an empty student output directory")
    torch.set_num_threads(2)
    started, stop_requested = time.monotonic(), False
    trainer = recorder = None
    status = {"pid": os.getpid(), "mode": args.mode, "worlds": args.worlds,
              "session_started_unix_s": time.time()}

    def set_status(stage, **extra):
        status.update(stage=stage, session_wall_seconds=time.monotonic() - started, **extra)
        durable_json(args.output / "status.json", status)
        print(json.dumps(status, allow_nan=False), flush=True)

    def stop(_number, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    set_status("building_full_object_bank")
    try:
        teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
        if teacher["kind"] != "teacher" or teacher["progress"]["iterations"] != 2000:
            raise ValueError("This paired experiment requires the completed 2000-update teacher")
        config = copy.deepcopy(teacher["configuration"])
        config["prior"]["path"] = str(args.prior.resolve())
        config["ppo"]["worlds"] = args.worlds
        drive = FingerDrive.from_config(config)
        if drive.enabled and not drive.training_approved:
            raise ValueError("Unaccepted experimental hand drive refused")
        bank = ObjectBank(args.data_root, config, dataset="ycb")
        if len(bank.variants) != 237 or len({v.object_id for v in bank.variants}) != 79:
            raise ValueError("Full 79-object/237-variant bank required")
        source_hashes = {
            str(path.relative_to(repository_root())): file_sha256(path)
            for path in sorted((repository_root() / "src/boya_blind_grasp").glob("*.py"))
        }
        source_hashes["scripts/train_student_distillation.py"] = file_sha256(Path(__file__))
        if args.resume:
            protocol = json.loads((args.output / "protocol.json").read_text())
            if (protocol["source_sha256"] != source_hashes
                    or protocol["teacher_sha256"] != file_sha256(args.teacher)
                    or protocol["mode"] != args.mode
                    or protocol["iterations_cap"] != args.iterations):
                raise ValueError("Student run source, teacher or budget differs on continuation")
        else:
            protocol = {
                "kind": "full_YCB_online_DAgger_student", "mode": args.mode,
                "source": "2609.31323v1 frozen-teacher student-visited-state DAgger",
                "worlds": args.worlds, "iterations_cap": args.iterations,
                "time_cap": None, "seed": args.seed,
                "budget_provenance": "engineering update budget; author student budget unpublished",
                "teacher_path": str(args.teacher.resolve()),
                "teacher_sha256": file_sha256(args.teacher),
                "teacher_progress": teacher["progress"],
                "data_root": str(args.data_root.resolve()),
                "prior_path": str(args.prior.resolve()), "prior_sha256": file_sha256(args.prior),
                "objects": 79, "object_variants": 237, "scales": config["objects"]["scales"],
                "physics_dt": config["task"]["physics_dt"],
                "policy_dt": config["task"]["physics_dt"] * config["task"]["policy_steps"],
                "dagger": config["dagger"],
                "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                "source_sha256": source_hashes,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=repository_root(), text=True).strip(),
                "initialization": (
                    "same seed and downstream weights; force weights zero; no proprio input"
                    if args.mode == "force_only" else
                    "same seed and common proprio weights; extra force columns zero"),
                "no_new_reward_or_physics_or_controller": True,
                "reset_execution": "same-world-count fresh strict prepared buffer; no sample reuse",
            }
            durable_json(args.output / "configuration.json", config)
            durable_json(args.output / "assets.json", bank.metadata)
            archive = args.output / "run_source"
            for rel in source_hashes:
                destination = archive / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repository_root() / rel, destination)
            durable_json(args.output / "protocol.json", protocol)
        resumed_update = read_student_checkpoint(args.resume)["progress"]["iterations"] \
            if args.resume else 0
        set_status("allocating_full_world_physics")
        # Resumption intentionally starts new physical episodes, not replay of old trajectories.
        env = WarpTask(bank, worlds=args.worlds, device=args.device,
                       seed=args.seed + resumed_update * 1000003,
                       prepared_reset_worlds=args.worlds)
        set_status("initializing_student_and_strict_reset", memory=memory(env.device))
        trainer = StudentDAgger(env, args.teacher, args.mode, seed=args.seed,
                                force_scale_n=args.force_scale_n)
        protocol["observation_contract"] = trainer.contract
        protocol["parameters"] = sum(p.numel() for p in trainer.student.parameters())
        durable_json(args.output / "protocol.json", protocol)
        previous_wall = 0.
        variant_count = len(bank.variants)
        counters = {key: torch.zeros(variant_count, dtype=torch.long, device=env.device)
                    for key in ("episodes", "successful_episodes", "fallen_episodes",
                                "unreachable_episodes")}
        if args.resume:
            saved = trainer.resume(args.resume)
            history = reconcile_metrics(args.output / "metrics.jsonl", saved)
            previous_wall = history[-1]["wall_seconds"]
            for key, counter in counters.items():
                counter.copy_(torch.tensor([row[key] for row in saved["extra"]["outcomes"]],
                                           device=env.device))
            durable_json(args.output / f"resume_{time.time_ns()}.json", {
                "source": str(args.resume.resolve()), "sha256": file_sha256(args.resume),
                "progress": asdict(trainer.progress),
                "semantics": saved["continuation_semantics"],
            })
        else:
            trainer.save(args.output / "student_000000.pt", include_replay=False)
        durable_json(args.output / "initial_reset_profile.json", env.last_reset_profile or {})
        if args.monitor_video:
            recorder = TrainingRecorder(env, args.output, seconds=10.,
                                        every_updates=args.video_every_updates, keep=8)
        contact_monitor = ContactMonitor(env)
        reward_statistics = RewardStatistics(env.worlds, env.device, env.task)
        diagnostics, step_counter = [], 0
        reset_rows = []
        original_reset = trainer.env.reset

        def reset(*positional, **keywords):
            set_status("settling_reset", progress=asdict(trainer.progress))
            before = time.monotonic()
            result = original_reset(*positional, **keywords)
            row = {"seconds": time.monotonic() - before,
                   "profile": env.last_reset_profile or {}}
            reset_rows.append(row)
            append_record(args.output / "reset_metrics.jsonl", row)
            return result

        trainer.env.reset = reset

        def before_step(action, _labels, _feature):
            if recorder:
                recorder.before_step(trainer.progress, action)

        def after_step(result):
            nonlocal step_counter
            if recorder:
                recorder.after_step(trainer.progress)
            _, reward, terminated, truncated, info = result
            done = terminated | truncated
            reward_statistics.observe(reward, info, env.physics_steps, done)
            counters["episodes"].add_(torch.bincount(env.variant_index[done],
                                                     minlength=variant_count))
            counters["successful_episodes"].add_(torch.bincount(
                env.variant_index[done & info["success"]], minlength=variant_count))
            for key, reason in (("fallen_episodes", 1), ("unreachable_episodes", 2)):
                if "failure_reason" in info:
                    counters[key].add_(torch.bincount(
                        env.variant_index[done & (info["failure_reason"] == reason)],
                        minlength=variant_count))
            diagnostics.append({
                "coverage_mean": float(info["coverage"].mean()),
                "height_mean_m": float(info["height"].mean()),
                "hold_fraction": float(info["hold"].mean()),
                "wrist_angle_overrun_max_deg": float(torch.rad2deg(
                    info["wrist_limit_violation_rad"].max())),
                "engaged_fraction": float(info["engaged"].float().mean()),
                "phase_fraction": float(info["phase"].float().mean()),
            })
            step_counter += 1
            if step_counter % 8 == 0:
                set_status("collecting_student", progress=asdict(trainer.progress),
                           policy_steps=step_counter, memory=memory(env.device),
                           latest_boundary_diagnostics=diagnostics[-1])

        set_status("student_ready", progress=asdict(trainer.progress), memory=memory(env.device))
        while trainer.progress.iterations < args.iterations:
            iteration_started = time.monotonic()
            diagnostics.clear()
            reset_rows.clear()
            collection = trainer.collect(before_step, after_step)
            set_status("updating_DAgger", progress=asdict(trainer.progress))
            training = trainer.update()
            record = {
                **asdict(trainer.progress), **collection, **training,
                "mode": args.mode, "iteration_seconds": time.monotonic() - iteration_started,
                "wall_seconds": previous_wall + time.monotonic() - started,
                "session_wall_seconds": time.monotonic() - started,
                **reward_statistics.drain(), "memory": memory(env.device),
                "boundary_diagnostics_mean": {
                    key: float(np.mean([row[key] for row in diagnostics]))
                    for key in diagnostics[0]},
                "boundary_diagnostics_max": {
                    key: max(row[key] for row in diagnostics) for key in diagnostics[0]},
                "reset_calls": len(reset_rows),
                "reset_wall_seconds": sum(row["seconds"] for row in reset_rows),
                "contact_depth_max_mm": contact_monitor.sample(),
                "teacher_unchanged": trainer.teacher_unchanged(),
            }
            outcomes = [
                {"object_id": variant.object_id, "scale": variant.scale,
                 **{key: int(value[i]) for key, value in counters.items()}}
                for i, variant in enumerate(bank.variants)]
            assert sum(row["episodes"] for row in outcomes) == trainer.progress.episodes
            assert sum(row["successful_episodes"] for row in outcomes) \
                == trainer.progress.successful_episodes
            set_status("saving_verified_checkpoint", progress=asdict(trainer.progress))
            trainer.save(args.output / "latest.pt", extra={"last_record": record,
                                                           "outcomes": outcomes})
            append_record(args.output / "metrics.jsonl", record)
            durable_json(args.output / "per_variant_training_outcomes.json", outcomes)
            if trainer.progress.iterations % 100 == 0:
                trainer.save(args.output / f"student_{trainer.progress.iterations:06d}.pt",
                             include_replay=False)
            set_status("training", progress=asdict(trainer.progress), latest=record)
            if stop_requested:
                break
        if recorder:
            recorder.close(trainer.progress)
        summary = {"stage": "finished" if not stop_requested else "stopped",
                   "progress": asdict(trainer.progress), "mode": args.mode,
                   "teacher_unchanged": trainer.teacher_unchanged(),
                   "training_success_is_not_independent_30s_evaluation": True}
        durable_json(args.output / "final_training_summary.json", summary)
        set_status(summary["stage"], progress=summary["progress"], memory=memory(env.device))
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error),
                   "traceback": traceback.format_exc(), "time_unix_s": time.time(),
                   "recoverable_cuda_allocation": isinstance(error, torch.OutOfMemoryError)
                   or any(token in str(error).lower() for token in
                          ("cuda_error_out_of_memory", "cuda allocation", "out of memory"))}
        durable_json(args.output / f"failure_{time.time_ns()}.json", failure)
        durable_json(args.output / "failure.json", failure)
        set_status("failed", failure=failure,
                   progress=asdict(trainer.progress) if trainer else None)
        raise


if __name__ == "__main__":
    main()
