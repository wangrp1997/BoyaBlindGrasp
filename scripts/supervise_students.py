"""Bounded recovery and GPU admission for the two explicit student jobs only."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from boya_blind_grasp.student_distillation import (
    durable_json,
    file_sha256,
    read_student_checkpoint,
)
from boya_blind_grasp.training_dashboard import process_alive, read_json


def choose_resume(run):
    """Choose a verified checkpoint; retain damaged bytes rather than fabricate state."""
    run = Path(run)
    errors = []
    for name in ("latest.pt", "latest.previous.pt"):
        path = run / name
        if not path.exists():
            continue
        try:
            saved = read_student_checkpoint(path)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError) as error:
            errors.append({"path": str(path), "error": repr(error)})
            continue
        if name == "latest.previous.pt" and (run / "latest.pt").exists():
            quarantine = run / f"invalid_checkpoint_{time.time_ns()}"
            quarantine.mkdir()
            for bad in (run / "latest.pt", run / "latest.pt.sha256.json"):
                if bad.exists():
                    bad.replace(quarantine / bad.name)
            durable_json(quarantine / "reason.json", {"errors": errors,
                         "fallback": str(path), "fallback_sha256": file_sha256(path)})
        return str(path), saved["progress"]
    if errors:
        raise ValueError(f"No verified student checkpoint: {errors}")
    return None, None


def free_gpu(uuid):
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    for line in text.splitlines():
        candidate, free, utilization = [part.strip() for part in line.split(",")]
        if candidate == uuid:
            return {"uuid": uuid, "free_gib": float(free) / 1024,
                    "utilization_percent": int(utilization)}
    raise ValueError("Selected GPU UUID is unavailable")


def runtime_environment(plan):
    root, workspace = Path(plan["root"]), Path(plan["workspace"])
    return dict(os.environ, CUDA_VISIBLE_DEVICES=plan["gpu_uuid"],
                BOYA_COLLISION_SCRATCH="1", PYTHONPATH=str(workspace / "src"),
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
                MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                PATH=str(root / ".venv/bin") + ":" + os.environ.get("PATH", ""))


def verify_sources(plan):
    workspace = Path(plan["workspace"])
    for rel, digest in plan["expected_source_hashes"].items():
        if file_sha256(workspace / rel) != digest:
            raise ValueError(f"Student runtime source changed: {rel}")
    if file_sha256(plan["teacher"]) != plan["teacher_sha256"]:
        raise ValueError("Frozen source teacher changed")


def launch(job, plan, gpu):
    verify_sources(plan)
    workspace, root, run = Path(plan["workspace"]), Path(plan["root"]), Path(job["run"])
    run.mkdir(parents=True, exist_ok=True)
    resume, progress = choose_resume(run)
    if (run / "protocol.json").exists() and resume is None:
        raise ValueError("Partial student run without a verified checkpoint; manual audit required")
    executable = str(root / ".venv/bin/python")
    command = [executable, "-u", str(workspace / "scripts/train_student_distillation.py"),
               "--teacher", plan["teacher"], "--prior", plan["prior"],
               "--data-root", plan["data_root"], "--mode", job["mode"],
               "--output", str(run), "--worlds", str(plan["worlds"]),
               "--iterations", str(plan["iterations"]), "--seed", str(plan["seed"]),
               "--monitor-video", "--video-every-updates", "10"]
    if resume:
        command.extend(("--resume", resume))
    env = runtime_environment(plan)
    with (run / "stdout.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(command, cwd=workspace, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
    if not process_alive(job.get("dashboard_pid")):
        with (run / "dashboard_stdout.log").open("ab", buffering=0) as log:
            dashboard = subprocess.Popen([
                executable, "-u", "-m", "boya_blind_grasp.student_dashboard",
                "--run", str(run), "--port", str(job["port"]), "--host", "127.0.0.1",
            ], cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        job["dashboard_pid"] = dashboard.pid
    job.update(state="running", pid=process.pid, attempts=job.get("attempts", 0) + 1,
               last_launch_unix_s=time.time(), resume_checkpoint=resume,
               resume_progress=progress, admission=gpu)
    durable_json(run / f"launch_{job['attempts']:02d}.json", {
        **job, "command": command, "source_commit": plan["source_commit"],
        "gpu_uuid": plan["gpu_uuid"], "minimum_free_gib": plan["minimum_free_gib"],
    })
    print(json.dumps({"event": "launched", **job}), flush=True)


def recoverable(failure):
    if failure.get("recoverable_cuda_allocation"):
        return True
    return any(token in failure.get("message", "").lower() for token in (
        "checkpoint checksum", "checkpoint readback", "pytorchstreamreader",
        "failed finding central directory"))


def tick(plan):
    for i, job in enumerate(plan["jobs"]):
        if job["state"] in ("complete", "stopped", "error"):
            continue
        run = Path(job["run"])
        if job["state"] == "running":
            if process_alive(job.get("pid")):
                continue
            status = read_json(run / "status.json", {})
            if status.get("stage") == "finished":
                job["state"] = "complete"
                continue
            if status.get("stage") == "stopped":
                job["state"] = "stopped"
                continue
            failure = read_json(run / "failure.json", {})
            if not recoverable(failure) or job["attempts"] >= 8:
                job.update(state="error", failure=failure or status)
                continue
            job.update(state="waiting", next_launch_unix_s=time.time() + 60,
                       previous_failure=failure)
        if time.time() < job.get("next_launch_unix_s", 0):
            continue
        # Admit the second job after the first has materialized full-size buffers
        # and committed an update, preventing simultaneous allocation peaks.
        if i:
            first = plan["jobs"][0]
            first_status = read_json(Path(first["run"]) / "status.json", {})
            if (first["state"] == "running"
                    and first_status.get("progress", {}).get("iterations", 0) < 1):
                continue
        gpu = free_gpu(plan["gpu_uuid"])
        job["latest_admission_probe"] = gpu
        if gpu["free_gib"] < plan["minimum_free_gib"]:
            continue
        try:
            launch(job, plan, gpu)
        except (ValueError, OSError, RuntimeError) as error:
            job.update(state="error", supervisor_error=repr(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    state = args.plan.with_name("state.json")
    with args.plan.with_name("supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = read_json(state)
        if saved:
            if saved["expected_source_hashes"] != plan["expected_source_hashes"]:
                raise ValueError("Supervisor source manifest differs")
            plan = saved
        plan["supervisor_pid"] = os.getpid()
        while True:
            verify_sources(plan)
            tick(plan)
            plan["updated_unix_s"] = time.time()
            durable_json(state, plan)
            if all(j["state"] in ("complete", "stopped", "error") for j in plan["jobs"]):
                break
            time.sleep(10)


if __name__ == "__main__":
    main()
