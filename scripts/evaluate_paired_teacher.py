"""Evaluate another frozen teacher in the completed baseline's exact test scenes.

Production checkpoint/resume validation stays unchanged. The baseline checkpoint
validates the evaluation environment through the original loader; a separate
strict contract check permits only the target teacher's training spawn catalog
and sampling mode to differ. Only the target model executes the grasp policy.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.learning import load_checkpoint as production_load_checkpoint
from scripts import audit_graspxl_frozen as graspxl_audit
from scripts import audit_ycb_frozen_evaluation as ycb_audit
from scripts import evaluate_graspxl_frozen as graspxl
from scripts import evaluate_ycb_frozen as core
from scripts import serve_frozen_evaluation as dashboard
from scripts import serve_graspxl_evaluation as graspxl_dashboard

BASE_INITIALIZE = core.initialize_worker
BASE_TRIAL = core.run_trial
SPAWN_CONFIG_KEYS = {
    "spawn_orientation",
    "support_pose_catalog",
    "support_pose_sampling",
    "support_pose_max_attempts",
}
SPAWN_ASSET_KEYS = {
    "fingerprint",
    "spawn_orientation",
    "support_pose_catalog_sha256",
    "support_pose_counts",
    "support_pose_sampling",
    "support_pose_max_attempts",
    "support_pose_production_compatible",
    "support_pose_validation_report_sha256",
}


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def checkpoint_contract(target, reference):
    """Reject any non-spawn change; do not rewrite either checkpoint's metadata."""
    if target["kind"] != "teacher" or reference["kind"] != "teacher":
        raise ValueError("Two teacher checkpoints required")
    if target["progress"]["iterations"] != 2000 or reference["progress"]["iterations"] != 2000:
        raise ValueError("Completed update-2000 teachers required")
    configs = [copy.deepcopy(checkpoint["configuration"]) for checkpoint in [target, reference]]
    for config in configs:
        for key in SPAWN_CONFIG_KEYS:
            config["task"].pop(key, None)
    if configs[0] != configs[1]:
        raise ValueError("Non-spawn training configuration differs")
    assets = [
        {k: v for k, v in checkpoint["assets"].items() if k not in SPAWN_ASSET_KEYS}
        for checkpoint in [target, reference]
    ]
    if assets[0] != assets[1] or target["interface"] != reference["interface"]:
        raise ValueError("Physical assets or policy interface differ")
    for key in ["mode", "beta"]:
        if target["prior"].get(key) != reference["prior"].get(key):
            raise ValueError("PCA mode or blend differs")
    for key in ["mean", "basis"]:
        if not np.array_equal(target["prior"][key], reference["prior"][key]):
            raise ValueError("PCA arrays differ")
    if target["model"].keys() != reference["model"].keys():
        raise ValueError("Network structures differ")
    for key, tensor in target["model"].items():
        if tensor.shape != reference["model"][key].shape or not torch.isfinite(tensor).all():
            raise ValueError("Network tensor shape or finite-value check failed")
    return dict(
        only_training_spawn_distribution_may_differ=True,
        production_loader_unchanged=True,
        target_checkpoint_metadata_unchanged=True,
        policy_interface_and_physics_equal=True,
        pca_arrays_equal=True,
    )


def load_pair(root):
    protocol = json.loads((root / "protocol.json").read_text())
    expected = protocol["paired_evaluation"]["reference_checkpoint_sha256"]
    if core.digest(root / "reference_teacher.pt") != expected:
        raise ValueError("Reference checkpoint changed")
    target = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    reference = torch.load(root / "reference_teacher.pt", map_location="cpu", weights_only=False)
    return target, reference, checkpoint_contract(target, reference)


def validate_environment(path, env, *, require_same_assets=True):
    root = core.WORKER["root"]
    if Path(path).resolve() != (root / "teacher.pt").resolve():
        raise ValueError("Unexpected inference checkpoint")
    if "paired_contract" not in core.WORKER:
        target, _, proof = load_pair(root)
        core.WORKER["paired_contract"] = proof
        core.WORKER["paired_target"] = target
    # The actual unchanged evaluation environment is checked by the official
    # loader using the checkpoint that originally ran this exact benchmark.
    production_load_checkpoint(
        root / "reference_teacher.pt", env, require_same_assets=require_same_assets
    )
    return core.WORKER["paired_target"]


def initial_difference(result, reference):
    if result["status"] != "valid" or reference["status"] != "valid":
        return None
    first, second = result["initial"], reference["initial"]
    for key in ["mass_multiplier", "gain_multiplier", "speed_multiplier", "settling_steps"]:
        if first[key] != second[key]:
            raise ValueError(f"Paired reset differs: {key}")
    error = max(
        float(np.max(np.abs(np.asarray(first[key]) - np.asarray(second[key]))))
        for key in ["object_pose", "goal"]
    )
    if error != 0.0:
        raise ValueError(f"Paired initial object pose/goal differs: {error}")
    return error


def paired_trial(trial):
    result = BASE_TRIAL(trial)
    initial_difference(result, core.WORKER["reference_results"][trial["trial_id"]])
    result["paired_initial_pose_and_goal_equal"] = result["status"] == "valid"
    root = core.WORKER["root"]
    durable_json(root / "episodes" / trial["trial_id"] / "result.json", result)
    if core.WORKER["protocol"]["dataset"] == "ycb":
        durable_json(root / "completed" / (trial["trial_id"] + ".json"), result)
    return result


def initialize_worker(output):
    BASE_INITIALIZE(output)
    root = core.WORKER["root"]
    core.WORKER["reference_results"] = json.loads((root / "reference_results.json").read_text())
    if core.WORKER["protocol"]["dataset"] == "graspxl":
        manifest = json.loads((root / "source_manifest.json").read_text())
        core.WORKER["source_entries"] = {row["id"]: row for row in manifest["objects"]}
    install_hooks()


def install_hooks():
    core.load_checkpoint = graspxl.load_checkpoint = validate_environment
    core.initialize_worker = graspxl.initialize_worker = initialize_worker
    core.run_trial = paired_trial
    core.atomic_json = graspxl.atomic_json = durable_json


def validate(root):
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    validator = (
        graspxl.validate_protocol if protocol["dataset"] == "graspxl" else core.validate_protocol
    )
    validator(root, protocol, trials)
    for name, expected in protocol["paired_evaluation"]["frozen_files_sha256"].items():
        if core.digest(root / name) != expected:
            raise ValueError(f"Paired input changed: {name}")
    load_pair(root)
    return protocol, trials


def prepare(args):
    baseline = args.baseline.resolve()
    original = json.loads((baseline / "protocol.json").read_text())
    previous_status = json.loads((baseline / "status.json").read_text())
    if previous_status["state"] != "complete" or previous_status["trajectory_audit"] != "passed":
        raise ValueError("Completed and audited reference evaluation required")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = root / "run_source/scripts"
    source.mkdir(parents=True)
    for name in [
        "evaluate_paired_teacher.py",
        "evaluate_ycb_frozen.py",
        "evaluate_graspxl_frozen.py",
        "audit_ycb_frozen_evaluation.py",
        "audit_graspxl_frozen.py",
        "serve_frozen_evaluation.py",
        "serve_graspxl_evaluation.py",
        "prepare_collision_decomposition.py",
        "decompose_graspxl_object.py",
    ]:
        shutil.copy2(Path(__file__).with_name(name), source / name)
    (source / "__init__.py").write_text("")
    for origin, name in [
        (args.checkpoint, "teacher.pt"),
        (baseline / "teacher.pt", "reference_teacher.pt"),
        (baseline / "configuration.toml", "configuration.toml"),
        (baseline / "position_prior.npz", "position_prior.npz"),
        (baseline / "protocol.json", "reference_protocol.json"),
    ]:
        shutil.copy2(origin, root / name)
    if original["dataset"] == "graspxl":
        shutil.copy2(baseline / "source_manifest.json", root / "source_manifest.json")
    all_trials = json.loads((baseline / "trials.json").read_text())
    trials = [row for row in all_trials if not args.trial_ids or row["trial_id"] in args.trial_ids]
    if args.trial_ids and len(trials) != len(set(args.trial_ids)):
        raise ValueError("Unknown pilot trial ID")
    if args.trial_ids:
        durable_json(root / "trials.json", trials)
    else:
        shutil.copy2(baseline / "trials.json", root / "trials.json")
    reference_results = {}
    for trial in trials:
        file = baseline / "episodes" / trial["trial_id"] / "result.json"
        reference_results[trial["trial_id"]] = core.existing_result(file, trial, original)
    durable_json(root / "reference_results.json", reference_results)
    checkpoint = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    reference = torch.load(root / "reference_teacher.pt", map_location="cpu", weights_only=False)
    proof = checkpoint_contract(checkpoint, reference)
    protocol = copy.deepcopy(original)
    protocol.pop("identity_sha256")
    protocol.update(
        checkpoint_sha256=core.digest(root / "teacher.pt"),
        checkpoint_progress=checkpoint["progress"],
        source_commit=args.source_commit,
        workers=args.workers,
        trials_sha256=core.json_digest(trials),
        pilot=bool(args.trial_ids),
    )
    files = [p for p in source.glob("*.py")]
    files += [
        root / name
        for name in [
            "reference_teacher.pt",
            "reference_protocol.json",
            "reference_results.json",
            "configuration.toml",
            "position_prior.npz",
        ]
    ]
    protocol["paired_evaluation"] = dict(
        teacher="multistable update 2000",
        reference_run=str(baseline),
        reference_protocol_sha256=original["identity_sha256"],
        reference_checkpoint_sha256=original["checkpoint_sha256"],
        trial_schedule_byte_identical=not args.trial_ids,
        initial_distribution="unchanged single-support benchmark, not training pose pool",
        reused_assets="same verified collision and support; errors remain untested asset slots",
        compatibility=proof,
        frozen_files_sha256={str(p.relative_to(root)): core.digest(p) for p in files},
    )
    if original["dataset"] == "graspxl":
        protocol["frozen_files_sha256"] = {
            name: core.digest(root / name) for name in original["frozen_files_sha256"]
        }
    else:
        shutil.copy2(source / "evaluate_ycb_frozen.py", root / "run_source/evaluate_ycb_frozen.py")
        protocol["source_sha256"] = core.digest(root / "run_source/evaluate_ycb_frozen.py")
    protocol["identity_sha256"] = core.json_digest(protocol)
    durable_json(root / "protocol.json", protocol)
    (root / "completed").mkdir()
    (root / "phases").mkdir()
    reused_valid = reused_errors = 0
    if protocol["dataset"] == "graspxl":
        for trial in trials:
            result = reference_results[trial["trial_id"]]
            if result["status"] != "valid":
                result = dict(
                    result,
                    protocol_sha256=protocol["identity_sha256"],
                    checkpoint_sha256=protocol["checkpoint_sha256"],
                    reused_preparation_error=True,
                    reference_protocol_sha256=original["identity_sha256"],
                )
                durable_json(root / "completed" / (trial["trial_id"] + ".json"), result)
                durable_json(root / "episodes" / trial["trial_id"] / "result.json", result)
                graspxl.phase(root, trial, "asset_error", reused=True)
                reused_errors += 1
                continue
            previous = baseline / "assets" / trial["object_id"]
            receipt_path = previous / "prepared.json"
            receipt = json.loads(receipt_path.read_text())
            if core.digest(receipt_path) != result["asset_receipt_sha256"]:
                raise ValueError("Reference asset receipt changed")
            if receipt["protocol_sha256"] != original["identity_sha256"]:
                raise ValueError("Reference preparation protocol changed")
            for name, expected in receipt["files_sha256"].items():
                if core.digest(previous / name) != expected:
                    raise ValueError("Reference collision/support asset changed")
            destination = root / "assets" / trial["object_id"]
            destination.mkdir(parents=True)
            (destination / "proxies").symlink_to(previous / "proxies", target_is_directory=True)
            shutil.copy2(previous / "support_catalog.json", destination / "support_catalog.json")
            receipt.update(
                protocol_sha256=protocol["identity_sha256"],
                reused_from=dict(
                    run=str(baseline),
                    protocol=original["identity_sha256"],
                    receipt_sha256=core.digest(receipt_path),
                ),
            )
            durable_json(destination / "prepared.json", receipt)
            reused_valid += 1
    validate(root)
    records = [json.loads(p.read_text()) for p in (root / "completed").glob("*.json")]
    publisher = graspxl.publish if protocol["dataset"] == "graspxl" else core.publish
    publisher(root, protocol, trials, records, "prepared", time.monotonic())
    durable_json(
        root / "paired_preflight.json",
        dict(
            trials=len(trials),
            reused_valid_assets=reused_valid,
            reused_asset_errors=reused_errors,
            compatibility=proof,
            trials_byte_identical=(root / "trials.json").read_bytes()
            == (baseline / "trials.json").read_bytes(),
            target_checkpoint_sha256=protocol["checkpoint_sha256"],
        ),
    )
    print(
        json.dumps(
            dict(
                output=str(root),
                trials=len(trials),
                reused_assets=reused_valid,
                preserved_asset_errors=reused_errors,
            )
        ),
        flush=True,
    )


def run(root):
    validate(root)
    install_hooks()
    protocol = json.loads((root / "protocol.json").read_text())
    runner = graspxl.run if protocol["dataset"] == "graspxl" else core.run
    runner(argparse.Namespace(output=root))


def audit(root, output):
    protocol, trials = validate(root)
    auditor = graspxl_audit.audit if protocol["dataset"] == "graspxl" else ycb_audit.audit
    report = auditor(root)
    reference = json.loads((root / "reference_results.json").read_text())
    compared = 0
    for trial in trials:
        path = root / "episodes" / trial["trial_id"] / "result.json"
        if not path.exists():
            continue
        result = core.existing_result(path, trial, protocol)
        if result["status"] == "valid":
            initial_difference(result, reference[trial["trial_id"]])
            compared += 1
    report.update(
        paired_initial_poses_and_goals_equal=compared,
        reference_protocol_sha256=protocol["paired_evaluation"]["reference_protocol_sha256"],
        compatibility=load_pair(root)[2],
    )
    durable_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


def serve(root, port):
    protocol, _ = validate(root)
    page = graspxl_dashboard.PAGE if protocol["dataset"] == "graspxl" else dashboard.PAGE
    page = page.replace(
        "沿用已完成训练的单姿态教师", "使用已完成2000更新的多姿态教师，与单姿态保持相同测试场景"
    )
    page = page.replace(
        "GPU上的多姿态训练继续运行。", "多姿态2000更新已完成；与单姿态测试使用相同摆放。"
    )
    page = page.replace("第2000更新教师", "多姿态第2000更新教师")
    page = page.replace("http://127.0.0.1:8768/", "http://127.0.0.1:8770/")
    page = page.replace("<h1>GraspXL 冻结教师泛化测试", "<h1>GraspXL 多姿态教师对照测试")
    page = page.replace("<h1>YCB 冻结教师评估", "<h1>YCB 多姿态教师对照测试")
    dashboard.PAGE = page
    ThreadingHTTPServer(("0.0.0.0", port), partial(dashboard.Handler, root=root)).serve_forever()


def driver(root):
    for mode in ["run", "audit"]:
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.evaluate_paired_teacher",
            mode,
            "--output",
            str(root),
        ]
        if mode == "audit":
            command += ["--report", str(root / "final_trajectory_audit.json")]
        code = subprocess.run(command, check=False).returncode
        if mode == "audit" or code:
            status = json.loads((root / "status.json").read_text())
            status["trajectory_audit"] = "passed" if code == 0 and mode == "audit" else "failed"
            status["trajectory_audit_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
            durable_json(root / "status.json", status)
        if code:
            raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "audit", "serve", "driver"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-commit", default="uncommitted")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--trial-ids", nargs="+")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "run":
        run(root)
    elif args.mode == "audit":
        audit(root, args.report or root / "final_trajectory_audit.json")
    elif args.mode == "serve":
        serve(root, args.port)
    else:
        driver(root)


if __name__ == "__main__":
    main()
