import importlib.util
import json
from pathlib import Path

import pytest

from boya_blind_grasp.robot import repository_root


def script(name):
    spec = importlib.util.spec_from_file_location(
        name, repository_root() / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("message", [
    "Failed to allocate 100663296 bytes on device 'cuda:0'",
    "Failed to allocate 2048 bytes on device 'cuda:1'",
])
def test_native_warp_failure_retries_after_delay_and_gpu_admission(tmp_path, monkeypatch, message):
    supervisor = script("supervise_students")
    script("supervise_student_allocation_recovery").extend_recovery(supervisor)
    run = tmp_path / "run"
    run.mkdir()
    (run / "status.json").write_text(json.dumps({"stage": "failed"}))
    (run / "failure.json").write_text(json.dumps({
        "type": "RuntimeError", "message": message, "recoverable_cuda_allocation": False,
    }))
    job = {"state": "running", "pid": 99, "attempts": 1, "run": str(run)}
    plan = {"jobs": [job], "gpu_uuid": "selected", "minimum_free_gib": 40}
    calls = []
    monkeypatch.setattr(supervisor, "process_alive", lambda pid: False)
    monkeypatch.setattr(supervisor.time, "time", lambda: 1000)
    monkeypatch.setattr(supervisor, "launch", lambda *args: calls.append(args))
    supervisor.tick(plan)
    assert job["state"] == "waiting" and job["next_launch_unix_s"] == 1060
    assert not calls
    monkeypatch.setattr(supervisor.time, "time", lambda: 1061)
    monkeypatch.setattr(supervisor, "free_gpu", lambda uuid: {"free_gib": 39})
    supervisor.tick(plan)
    assert not calls
    monkeypatch.setattr(supervisor, "free_gpu", lambda uuid: {"free_gib": 58})
    supervisor.tick(plan)
    assert len(calls) == 1
    calls.clear()
    job.update(state="running", attempts=8)
    supervisor.tick(plan)
    assert job["state"] == "error" and not calls


@pytest.mark.parametrize("message", [
    "Failed to allocate 100663296 bytes on device 'cpu'",
    "Failed to allocate 0 bytes on device 'cuda:0'",
    "Failed to allocate -1 bytes on device 'cuda:0'",
    "Non-finite fingertip force",
    "Actual wrist angle exceeds bounds",
    "Student observation contract differs",
    "Failed to allocate 100 bytes on device 'cuda:0'; invalid configuration",
])
def test_unrelated_errors_remain_nonrecoverable(message):
    supervisor = script("supervise_students")
    script("supervise_student_allocation_recovery").extend_recovery(supervisor)
    assert not supervisor.recoverable({"type": "RuntimeError", "message": message})
    assert supervisor.recoverable({"message": "Student checkpoint checksum differs"})


def test_manager_requires_its_own_hash_and_frozen_supervisor_source(tmp_path):
    manager = script("supervise_student_allocation_recovery")
    relative = "scripts/supervise_students.py"
    workspace = repository_root()
    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"test teacher")
    plan = {
        "workspace": str(workspace), "teacher": str(teacher),
        "teacher_sha256": manager.sha256(teacher),
        "expected_source_hashes": {relative: manager.sha256(workspace / relative)},
        "allocation_recovery_manager": {
            "path": str(Path(manager.__file__).resolve()),
            "sha256": manager.sha256(manager.__file__),
        },
    }
    loaded = manager.load_frozen_supervisor(plan)
    assert loaded.recoverable({
        "type": "RuntimeError", "message": "Failed to allocate 100 bytes on device 'cuda:0'"})
    plan["expected_source_hashes"][relative] = "0" * 64
    with pytest.raises(ValueError, match="Frozen student runtime source changed"):
        manager.load_frozen_supervisor(plan)
    plan["allocation_recovery_manager"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manager source differs"):
        manager.load_frozen_supervisor(plan)


def test_adopting_live_training_keeps_pid_and_attempt_count_without_gpu_admission(monkeypatch):
    supervisor = script("supervise_students")
    script("supervise_student_allocation_recovery").extend_recovery(supervisor)
    job = {"state": "running", "pid": 123, "attempts": 1, "run": "/unused/live/run"}
    plan = {"jobs": [job], "gpu_uuid": "already_allocated", "minimum_free_gib": 40}
    monkeypatch.setattr(supervisor, "process_alive", lambda pid: pid == 123)

    def unexpected(*args):
        pytest.fail("Adopting an existing live worker must not launch or allocate again")

    monkeypatch.setattr(supervisor, "launch", unexpected)
    monkeypatch.setattr(supervisor, "free_gpu", unexpected)
    supervisor.tick(plan)
    assert job == {"state": "running", "pid": 123, "attempts": 1, "run": "/unused/live/run"}
