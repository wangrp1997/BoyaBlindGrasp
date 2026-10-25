"""Capture native support diagnostics and abort a reported capacity overflow."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--native-python", type=Path, required=True)
    args, child_args = parser.parse_known_args()
    environment = dict(
        os.environ,
        OMNI_KIT_ACCEPT_EULA="YES",
        CUDA_VISIBLE_DEVICES="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    overflow = None
    with args.log.open("x") as log:
        process = subprocess.Popen(
            [str(args.native_python), *child_args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
        )
        for line in process.stdout:
            log.write(line)
            if line.startswith(("CANONDEX_SUPPORT ", "TEMPLATE_NATIVE_AUDIT_DONE ")):
                print(line.rstrip(), flush=True)
            if "PhysX error:" in line and any(
                s in line for s in ("Capacity", "capacity", "overflow", "miss interactions")
            ):
                overflow = line.rstrip()
                process.terminate()
                break
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
    receipt = dict(
        command=[str(args.native_python), *child_args], returncode=code, overflow=overflow
    )
    args.log.with_suffix(".exit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    raise SystemExit(0 if code == 0 and overflow is None else 1)


if __name__ == "__main__":
    main()
