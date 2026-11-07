"""Verify and restore NUL receipt copies using intact mirrors and frozen trace audits.

Never recreate simulation outcomes or change evaluation source. A valid intact
mirror is replay-audited in a separate view of the same immutable protocol before
its bytes can replace a damaged copy. Both missing/corrupt mirrors stop repair.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if path.read_bytes() != data:
        raise ValueError("Repaired receipt readback differs")


def publish(path, value):
    publish_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def audit_command(item, root, report):
    workspace = Path(item["execution_pythonpath"].split(os.pathsep)[-1]).parent
    env = {**os.environ, "PYTHONPATH": item["execution_pythonpath"], "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    code = ("from pathlib import Path; import sys; "
            "from scripts.evaluate_students_frozen import audit; "
            "audit(Path(sys.argv[1]),Path(sys.argv[2]))")
    result = subprocess.run([sys.executable, "-c", code, str(root), str(report)],
                            cwd=workspace, env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return json.loads(report.read_text())


def restore(item, trial_id, damaged, mirror, suite):
    root = Path(item["output"])
    bad = damaged.read_bytes()
    good = mirror.read_bytes()
    if not bad or bad.strip(b"\x00"):
        raise ValueError("Only the documented all-NUL corruption is automatically recoverable")
    result = json.loads(good)
    protocol = json.loads((root / "protocol.json").read_text())
    trial = next(t for t in json.loads((root / "trials.json").read_text())
                 if t["trial_id"] == trial_id)
    if (result["protocol_sha256"] != protocol["identity_sha256"]
            or result["checkpoint_sha256"] != protocol["checkpoint_sha256"]
            or any(result[k] != trial[k] for k in trial)):
        raise ValueError("Intact mirror does not belong to the exact protocol and trial")
    directory = suite / "record_repairs" / (item["key"] + "_" + trial_id + "_" + uuid.uuid4().hex)
    directory.mkdir(parents=True)
    publish_bytes(directory / "original_nul_bytes.bin", bad)
    if result["status"] == "valid":
        shadow = directory / "audit_view"
        shadow.mkdir()
        for name in protocol["frozen_files_sha256"]:
            destination = shadow / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(root / name)
        (shadow / "protocol.json").symlink_to(root / "protocol.json")
        # trials is normally already in frozen_files; keep the guard generic.
        if not (shadow / "trials.json").exists():
            (shadow / "trials.json").symlink_to(root / "trials.json")
        if protocol["dataset"] == "graspxl":
            (shadow / "assets").symlink_to(root / "assets", target_is_directory=True)
        completed = shadow / "completed" / (trial_id + ".json")
        completed.parent.mkdir()
        completed.symlink_to(mirror)
        episode = shadow / "episodes" / trial_id
        episode.mkdir(parents=True)
        (episode / "result.json").symlink_to(mirror)
        (episode / "trajectory.npz").symlink_to(root / "episodes" / trial_id / "trajectory.npz")
        report = audit_command(item, shadow, directory / "independent_trace_audit.json")
        if report["valid_traces_replayed"] != 1 or not report["model_unchanged"]:
            raise ValueError("Single intact record did not pass the full frozen trace audit")
    elif result.get("reused_preparation_error"):
        reference = json.loads((root / "reference_results.json").read_text())[trial_id]
        if reference["status"] == "valid":
            raise ValueError("Original asset error mirror is inconsistent")
    else:
        raise ValueError("No frozen trace for this error record; manual inspection required")
    if damaged.read_bytes() != bad or mirror.read_bytes() != good:
        raise ValueError("A receipt changed while independent verification was running")
    publish_bytes(damaged, good)
    receipt = dict(
        repaired_unix_s=time.time(), run=item["key"], trial_id=trial_id,
        damaged=str(damaged), intact_mirror=str(mirror), original_sha256=digest(bad),
        original_bytes=len(bad), restored_sha256=digest(good), evidence=str(directory),
        exact_mirror_bytes_restored=True, no_simulation_rerun=True,
    )
    publish(directory / "repair_receipt.json", receipt)
    return receipt


def scan(plan, suite):
    repairs = []
    for item in plan["runs"]:
        root = Path(item["output"])
        for completed in sorted((root / "completed").glob("*.json")):
            episode = root / "episodes" / completed.stem / "result.json"
            pair = [completed, episode]
            valid = []
            for path in pair:
                try:
                    json.loads(path.read_text())
                    valid.append(True)
                except ValueError:
                    valid.append(False)
            if valid == [True, True]:
                if completed.read_bytes() != episode.read_bytes():
                    raise ValueError(f"Different parseable receipt copies: {completed}")
            elif valid.count(True) == 1:
                bad = pair[valid.index(False)]
                good = pair[valid.index(True)]
                repairs.append(restore(item, completed.stem, bad, good, suite))
            else:
                raise ValueError(f"Neither receipt copy is valid: {completed}")
    return repairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    suite = args.plan.resolve().parent
    state_path = suite / "record_guard_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(repairs=[])
    own_sha = digest(Path(__file__).read_bytes())
    state.update(pid=os.getpid(), source_sha256=own_sha)
    while True:
        try:
            state["repairs"].extend(scan(json.loads(args.plan.read_text()), suite))
            if digest(Path(__file__).read_bytes()) != own_sha:
                raise ValueError("Record guard source changed")
            state.update(stage="watching", checked_unix_s=time.time())
            state.pop("error", None)
            publish(state_path, state)
            print(json.dumps(dict(repairs=len(state["repairs"]), stage=state["stage"])), flush=True)
            if args.once:
                return
            plan = json.loads(args.plan.read_text())
            statuses = [json.loads((Path(item["output"]) / "status.json").read_text())
                        for item in plan["runs"]]
            if all(s["state"] == "complete" for s in statuses):
                for item, status in zip(plan["runs"], statuses):
                    if status.get("trajectory_audit") == "passed":
                        continue
                    # A failed final audit can be repeated only after receipt repair;
                    # no rollout, score or checkpoint changes occur here.
                    out = Path(item["output"])
                    report = audit_command(item, out, out / "recovered_final_trajectory_audit.json")
                    if not report["all_trials_complete"]:
                        raise ValueError("Final repair audit is incomplete")
                    status["trajectory_audit"] = "passed"
                    status["trajectory_audit_recovered_by_record_guard"] = True
                    publish(out / "status.json", status)
                state.update(stage="complete", checked_unix_s=time.time())
                publish(state_path, state)
                return
        except Exception as error:
            state.update(stage="needs_inspection", error=f"{type(error).__name__}: {error}",
                         checked_unix_s=time.time())
            publish(state_path, state)
            raise
        time.sleep(30)


if __name__ == "__main__":
    main()
