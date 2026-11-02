"""Extend a frozen student supervisor to recognize native Warp CUDA allocation failures.

The learner, checkpoint contract, GPU admission, retry limit and explicit-stop
handling remain those of the verified original supervisor. This separate entry
point lets an interrupted job recover without changing another running job's
frozen source files.
"""

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extend_recovery(supervisor):
    previous = supervisor.recoverable

    def recoverable(failure):
        if previous(failure):
            return True
        return failure.get("type") == "RuntimeError" and re.fullmatch(
            r"Failed to allocate [1-9][0-9]* bytes on device 'cuda:[0-9]+'",
            failure.get("message", "").strip(),
        ) is not None

    supervisor.recoverable = recoverable
    return supervisor


def load_frozen_supervisor(plan):
    workspace = Path(plan["workspace"])
    manager = plan["allocation_recovery_manager"]
    if (Path(manager["path"]).resolve() != Path(__file__).resolve()
            or sha256(__file__) != manager["sha256"]):
        raise ValueError("Allocation recovery manager source differs")
    for relative, digest in plan["expected_source_hashes"].items():
        if sha256(workspace / relative) != digest:
            raise ValueError(f"Frozen student runtime source changed: {relative}")
    relative = "scripts/supervise_students.py"
    if relative not in plan["expected_source_hashes"]:
        raise ValueError("Frozen supervisor missing from source manifest")
    spec = importlib.util.spec_from_file_location("frozen_student_supervisor", workspace / relative)
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    supervisor.verify_sources(plan)
    return extend_recovery(supervisor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    supervisor = load_frozen_supervisor(json.loads(args.plan.read_text()))
    # The original entry point retains its lock, checkpoint verification,
    # 40 GiB admission, bounded retries and stopped/finished terminal states.
    supervisor.main()


if __name__ == "__main__":
    main()
