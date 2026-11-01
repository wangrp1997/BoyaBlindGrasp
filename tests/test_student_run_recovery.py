import importlib.util
import json

import pytest

from boya_blind_grasp.robot import repository_root


def script(name):
    path = repository_root() / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("interrupted", ["checkpoint_before_log", "rollback", "bad_tail"])
def test_metrics_reconcile_only_verified_commit_and_preserve_orphaned_rows(tmp_path, interrupted):
    runner = script("train_student_distillation")
    path = tmp_path / "metrics.jsonl"
    first, second, third = [{"iterations": i, "transitions": i * 32} for i in (1, 2, 3)]
    rows = [first] if interrupted == "checkpoint_before_log" else [first, second]
    if interrupted == "rollback":
        rows.append(third)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    if interrupted == "bad_tail":
        text += '\0' * 15
    path.write_text(text)
    checkpoint = {"progress": {"iterations": 2}, "extra": {"last_record": second}}
    assert runner.reconcile_metrics(path, checkpoint) == [first, second]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [first, second]
    backups = list(tmp_path.glob("metrics_orphaned_*.jsonl"))
    assert bool(backups) == (interrupted != "checkpoint_before_log")


def test_metrics_reconciliation_rejects_missing_middle_or_conflicting_commit(tmp_path):
    runner = script("train_student_distillation")
    path = tmp_path / "metrics.jsonl"
    checkpoint = {"progress": {"iterations": 3},
                  "extra": {"last_record": {"iterations": 3, "transitions": 96}}}
    for rows in ([{"iterations": 1}, {"iterations": 3}],
                 [{"iterations": 1}, {"iterations": 2},
                  {"iterations": 3, "transitions": 95}]):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError):
            runner.reconcile_metrics(path, checkpoint)


def test_supervisor_recovery_is_limited_to_allocation_or_verified_copy_failure():
    supervisor = script("supervise_students")
    assert supervisor.recoverable({"recoverable_cuda_allocation": True})
    assert supervisor.recoverable({"message": "Student checkpoint checksum differs"})
    assert not supervisor.recoverable({"message": "Non-finite fingertip force"})
    assert not supervisor.recoverable({"message": "Actual wrist angle exceeds bounds"})
    assert not supervisor.recoverable({"message": "Student observation contract differs"})


def test_supervisor_waits_for_first_full_allocation_and_preserves_explicit_stop(tmp_path,
                                                                             monkeypatch):
    supervisor = script("supervise_students")
    calls = []
    monkeypatch.setattr(supervisor, "process_alive", lambda pid: pid == 100)
    monkeypatch.setattr(supervisor, "free_gpu", lambda uuid: {"free_gib": 90})
    monkeypatch.setattr(supervisor, "launch", lambda *args: calls.append(args))
    first = tmp_path / "a"
    first.mkdir()
    plan = {"gpu_uuid": "test", "minimum_free_gib": 40,
            "jobs": [{"run": str(first), "state": "running", "pid": 100},
                     {"run": str(tmp_path / "b"), "state": "waiting"}]}
    (first / "status.json").write_text(json.dumps({"progress": {"iterations": 0}}))
    supervisor.tick(plan)
    assert not calls
    (first / "status.json").write_text(json.dumps({"progress": {"iterations": 1}}))
    supervisor.tick(plan)
    assert len(calls) == 1
    plan["jobs"][0]["pid"] = 99
    (first / "status.json").write_text(json.dumps({"stage": "stopped"}))
    plan["jobs"][1]["state"] = "stopped"
    supervisor.tick(plan)
    assert plan["jobs"][0]["state"] == "stopped"
    assert len(calls) == 1
