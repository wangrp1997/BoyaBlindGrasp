"""Prepare GraspXL collision/support assets and evaluate a frozen YCB teacher.

Each source keeps its predeclared slot, including asset/reset errors. Geometry
and support preparation finish before the teacher acts; outcomes never select
the mesh list, orientation search, or replacement trials.
"""

import argparse
import concurrent.futures
import copy
import json
import multiprocessing
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from boya_blind_grasp.learning import load_checkpoint
from boya_blind_grasp.settling import (
    ResetNotSettledError,
    Settling,
    spawn_clearance,
    within_pose_window,
)
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from boya_blind_grasp.training_dashboard import atomic_json
from scripts import evaluate_ycb_frozen as core


def validate_protocol(root, protocol, trials):
    identity = {k: v for k, v in protocol.items() if k != "identity_sha256"}
    if core.json_digest(identity) != protocol["identity_sha256"]:
        raise ValueError("GraspXL protocol changed")
    for name, expected in protocol["frozen_files_sha256"].items():
        if core.digest(root / name) != expected:
            raise ValueError(f"Frozen evaluation input changed: {name}")
    if core.json_digest(trials) != protocol["trials_sha256"]:
        raise ValueError("GraspXL trial schedule changed")
    for name, expected in protocol["runtime_files_sha256"].items():
        if core.digest(Path(protocol["runtime_root"]) / name) != expected:
            raise ValueError(f"Training runtime changed: {name}")
    for name, expected in protocol["tool_files_sha256"].items():
        if core.digest(Path(protocol["tool_path"]) / name) != expected:
            raise ValueError(f"Collision preparation tool changed: {name}")
    manifest = Path(protocol["data_root"]) / "graspxl/manifest.json"
    if core.digest(manifest) != protocol["dataset_manifest_sha256"]:
        raise ValueError("GraspXL source manifest changed")


def phase(root, trial, state, **details):
    atomic_json(
        root / "phases" / (trial["trial_id"] + ".json"),
        dict(trial_id=trial["trial_id"], state=state, updated=time.time(), **details),
    )


def orientation_candidates():
    h = np.sqrt(0.5)
    return [
        np.array(q, dtype=float)
        for q in (
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [h, h, 0, 0],
            [h, -h, 0, 0],
            [h, 0, h, 0],
            [h, 0, -h, 0],
            [0.5, 0.5, 0.5, 0.5],
        )
    ]


def find_support(env, original_task, maximum_seconds):
    """Observe genuine dynamics; require the original pose window plus 2s more."""
    settings = Settling.from_task(original_task)
    assert settings.mode == "pose_window_v1"
    dt = original_task["physics_dt"]
    required = int(np.ceil((settings.hold + 2.0) / dt))
    address = env.index.object_qpos
    table = env.model.geom("table").id
    table_top = env.model.geom_pos[table, 2] + env.model.geom_size[table, 2]
    vertices = env.bank.proxies.support_vertices[0]
    object_geoms = set(env.bank.proxies.geoms)
    attempts = []
    for attempt, quaternion in enumerate(orientation_candidates()):
        env.reset(seed=0, variant=0, randomize=False)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quaternion)
        bottom = float((vertices @ rotation.reshape(3, 3).T)[:, 2].min())
        env.data.qpos[address : address + 7] = [
            *original_task["spawn_xy"],
            table_top - bottom + spawn_clearance(original_task),
            *quaternion,
        ]
        mujoco.mj_forward(env.model, env.data)
        reference = env.data.qpos[address : address + 7].copy()
        consecutive = 0
        maximum_position = maximum_rotation = 0.0
        for step in range(round(maximum_seconds / dt)):
            mujoco.mj_step(env.model, env.data)
            pose = env.data.qpos[address : address + 7].copy()
            if not np.isfinite(pose).all() or not np.isfinite(env.data.qvel).all():
                raise FloatingPointError("Non-finite support preparation trajectory")
            on_table = pose[2] >= table_top and np.all(
                abs(pose[:2] - env.model.geom_pos[table, :2]) <= env.model.geom_size[table, :2]
            )
            stable = bool(within_pose_window(pose, reference, settings)) and on_table
            if stable:
                consecutive += 1
                maximum_position = max(
                    maximum_position, float(np.linalg.norm(pose[:3] - reference[:3]))
                )
                angle = 2 * np.arccos(np.clip(abs(pose[3:] @ reference[3:]), 0, 1))
                maximum_rotation = max(maximum_rotation, float(angle))
            else:
                reference = pose.copy()
                consecutive = 0
                maximum_position = maximum_rotation = 0.0
            if consecutive < required:
                continue
            contacts = []
            for contact in env.data.contact:
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 in object_geoms or g2 in object_geoms:
                    other = g2 if g1 in object_geoms else g1
                    contacts.append(other)
            if table not in contacts or any(g != table for g in contacts):
                break
            return dict(
                object_id=env.variant.object_id,
                scale=1.0,
                source_mesh_sha256=env.variant.source_sha256,
                source_frame_center=env.variant.source_center.tolist(),
                pose_wxyz=pose.tolist(),
                preparation_orientation_index=attempt,
                preparation_wait_seconds=(step + 1) * dt,
                observed_stable_seconds=consecutive * dt,
                maximum_window_position_excursion_m=maximum_position,
                maximum_window_rotation_excursion_rad=maximum_rotation,
                final_velocity=env.data.qvel[
                    env.index.object_dof : env.index.object_dof + 6
                ].tolist(),
                object_table_contacts=len(contacts),
                previous_rejected_orientations=attempts,
            )
        attempts.append(dict(orientation_index=attempt, integrated_seconds=(step + 1) * dt))
    raise ResetNotSettledError(f"No stable table support after fixed orientations: {attempts}")


def prepare_assets(trial):
    state = core.WORKER
    root, protocol = state["root"], state["protocol"]
    destination = root / "assets" / trial["object_id"]
    destination.mkdir(parents=True, exist_ok=True)
    proxy_root = destination / "proxies"
    proxy_root.mkdir(exist_ok=True)
    manifest_path = proxy_root / "manifest.json"
    catalog_path = destination / "support_catalog.json"
    prepared = destination / "prepared.json"
    entry = state["source_entries"][trial["object_id"]]
    source_root = Path(protocol["data_root"]) / "graspxl"
    if core.digest(source_root / entry["mesh"]) != entry["mesh_sha256"]:
        raise ValueError("GraspXL mesh hash mismatch")
    config = load_config(root / "configuration.toml")
    config["prior"]["path"] = str(root / "position_prior.npz")
    config["objects"].update(
        ids=[trial["object_id"]], scales=[1.0], collision_proxy_manifest=str(manifest_path)
    )
    config["task"]["support_pose_catalog"] = str(catalog_path)
    if prepared.exists():
        receipt = json.loads(prepared.read_text())
        if receipt["protocol_sha256"] != protocol["identity_sha256"]:
            raise ValueError("Prepared geometry belongs to a different protocol")
        for name, expected in receipt["files_sha256"].items():
            if core.digest(destination / name) != expected:
                raise ValueError("Prepared collision/support assets changed")
        return config, receipt
    phase(root, trial, "collision")
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.decompose_graspxl_object",
        "--manifest",
        str(root / "source_manifest.json"),
        "--object-id",
        trial["object_id"],
        "--source-root",
        str(source_root),
        "--output",
        str(proxy_root),
        "--tool-path",
        protocol["tool_path"],
        "--threshold",
        str(protocol["coacd_threshold"]),
    ]
    with (destination / "decomposition.log").open("ab", buffering=0) as log:
        try:
            process = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=protocol["coacd_timeout_seconds"],
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Native CoACD asset preparation exceeded 900s") from error
    if process.returncode:
        raise RuntimeError(f"Native CoACD exited {process.returncode}; see decomposition.log")
    proxy = json.loads((proxy_root / trial["object_id"] / "entry.json").read_text())
    atomic_json(
        manifest_path,
        dict(
            mode="coacd_v1",
            original_dataset_modified=False,
            objects=[proxy],
            source_manifest_sha256=protocol["dataset_manifest_sha256"],
            preparation_protocol_sha256=protocol["identity_sha256"],
        ),
    )
    phase(root, trial, "support", collision_pieces=len(proxy["pieces"]))
    preparation_config = copy.deepcopy(config)
    preparation_config["task"].update(
        spawn_orientation="mesh_frame", settle_mode="fixed", settle_seconds=0.0
    )
    bank = ObjectBank(
        source_root.parent,
        preparation_config,
        object_ids=[trial["object_id"]],
        scales=[1.0],
        dataset="graspxl",
    )
    env = PaperTaskEnv(bank, evaluation=True, seed=0)
    row = find_support(env, config["task"], protocol["support_maximum_seconds_per_orientation"])
    atomic_json(
        catalog_path,
        dict(
            mode="verified_support_pose_v1",
            object_frame="mesh_com_v1",
            entries=[row],
            collision_proxy_manifest_sha256=core.digest(manifest_path),
            preparation_protocol_sha256=protocol["identity_sha256"],
            limitation="CPU offline support preparation; "
            "randomized production reset is still required",
        ),
    )
    receipt = dict(
        protocol_sha256=protocol["identity_sha256"],
        source_mesh_sha256=entry["mesh_sha256"],
        collision_pieces=len(proxy["pieces"]),
        files_sha256={
            str(p.relative_to(destination)): core.digest(p)
            for p in [
                manifest_path,
                catalog_path,
                *(proxy_root / piece["file"] for piece in proxy["pieces"]),
            ]
        },
        support=row,
    )
    atomic_json(prepared, receipt)
    return config, receipt


def initialize_worker(output):
    core.initialize_worker(output)
    root = core.WORKER["root"]
    manifest = json.loads((root / "source_manifest.json").read_text())
    core.WORKER["source_entries"] = {r["id"]: r for r in manifest["objects"]}


def run_object(trial):
    state = core.WORKER
    root = state["root"]
    stage = "collision_or_support_preparation"
    started = time.monotonic()
    try:
        config, assets = prepare_assets(trial)
        phase(root, trial, "reset", collision_pieces=assets["collision_pieces"])
        stage = "production_reset"
        bank = ObjectBank(
            Path(state["protocol"]["data_root"]),
            config,
            object_ids=[trial["object_id"]],
            scales=[1.0],
            dataset="graspxl",
        )
        env = PaperTaskEnv(bank, evaluation=True, seed=0)
        assert bank.variants[0].source_sha256 == trial["mesh_sha256"]
        adapter = SimpleNamespace(
            device=torch.device("cpu"), config=config, bank=bank, index=env.index, prior=env.prior
        )
        load_checkpoint(root / "teacher.pt", adapter, require_same_assets=False)
        # The common rollout uses this already validated unseen-object environment.
        # Its original YCB-only asset constructor is never entered.
        state["cache"] = (trial["object_id"], bank, env)
        phase(root, trial, "evaluation", collision_pieces=assets["collision_pieces"])
        stage = "policy_evaluation"
        result = core.run_trial(trial)
        result["asset_receipt_sha256"] = core.digest(
            root / "assets" / trial["object_id"] / "prepared.json"
        )
        result["preparation_and_evaluation_wall_seconds"] = time.monotonic() - started
        result["asset_validation"] = dict(
            collision_pieces=assets["collision_pieces"],
            support_catalog_sha256=core.digest(Path(config["task"]["support_pose_catalog"])),
            collision_manifest_sha256=bank.proxies.digest,
            source_mesh_sha256=bank.variants[0].source_sha256,
            checkpoint_physics_and_interface_compatible=True,
        )
    except ResetNotSettledError as error:
        result = dict(
            **trial,
            status="initialization_error",
            success=None,
            error_stage=stage,
            error=str(error),
            protocol_sha256=state["protocol"]["identity_sha256"],
            checkpoint_sha256=state["protocol"]["checkpoint_sha256"],
        )
    except (ValueError, RuntimeError, FloatingPointError) as error:
        result = dict(
            **trial,
            status="asset_error" if stage != "policy_evaluation" else "simulation_error",
            success=None,
            error_stage=stage,
            error=f"{type(error).__name__}: {error}",
            protocol_sha256=state["protocol"]["identity_sha256"],
            checkpoint_sha256=state["protocol"]["checkpoint_sha256"],
        )
    finally:
        state["cache"] = None
    result["pipeline_wall_seconds"] = time.monotonic() - started
    phase(root, trial, "complete" if result["status"] == "valid" else result["status"])
    atomic_json(root / "episodes" / trial["trial_id"] / "result.json", result)
    # Only this final receipt commits a trial; an interrupted rollout is rerun with its same seed.
    atomic_json(root / "completed" / (trial["trial_id"] + ".json"), result)
    return result


def publish(root, protocol, trials, records, state, started):
    summary = core.publish(root, protocol, trials, records, state, started)
    phases = Counter(json.loads(p.read_text())["state"] for p in (root / "phases").glob("*.json"))
    summary.update(
        dataset="graspxl",
        phase_counts=dict(phases),
        error_types=dict(Counter(r["status"] for r in records if r["status"] != "valid")),
        confirmed_success_fraction_of_predeclared_list=summary["successes"] / len(trials),
        per_size_group=[],
    )
    for group in ["small", "medium", "large"]:
        selected = [r for r in records if r["size_group"] == group]
        valid = [r for r in selected if r["status"] == "valid"]
        summary["per_size_group"].append(
            dict(
                size_group=group,
                planned=sum(t["size_group"] == group for t in trials),
                completed=len(selected),
                valid=len(valid),
                errors=len(selected) - len(valid),
                successes=sum(r["success"] for r in valid),
            )
        )
    atomic_json(root / "status.json", summary)
    return summary


def run(args):
    root = args.output.resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    validate_protocol(root, protocol, trials)
    records, pending = [], []
    for trial in trials:
        path = root / "completed" / (trial["trial_id"] + ".json")
        if path.exists():
            records.append(core.existing_result(path, trial, protocol))
        else:
            pending.append(trial)
    started = time.monotonic()
    publish(root, protocol, trials, records, "running", started)
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=protocol["workers"],
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(str(root),),
    )
    futures = {}
    last_published = time.monotonic()
    try:
        futures = {pool.submit(run_object, t): t for t in pending}
        while futures:
            done, _ = concurrent.futures.wait(
                futures, timeout=10, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                futures.pop(future)
                result = future.result()
                records.append(result)
                print(
                    json.dumps(
                        dict(
                            completed=len(records),
                            planned=len(trials),
                            trial=result["trial_id"],
                            status=result["status"],
                            success=result["success"],
                            error=result.get("error"),
                        )
                    ),
                    flush=True,
                )
            if not futures or time.monotonic() - last_published >= 10:
                publish(root, protocol, trials, records, "running", started)
                last_published = time.monotonic()
    except BaseException as error:
        for future in futures:
            future.cancel()
        summary = publish(root, protocol, trials, records, "failed", started)
        summary["fatal_error"] = f"{type(error).__name__}: {error}"
        atomic_json(root / "status.json", summary)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    publish(root, protocol, trials, records, "complete", started)


def prepare(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = root / "run_source/scripts"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    scripts = [
        Path(__file__),
        Path(core.__file__),
        Path(__file__).with_name("prepare_collision_decomposition.py"),
        Path(__file__).with_name("decompose_graspxl_object.py"),
        Path(__file__).with_name("audit_graspxl_frozen.py"),
        Path(__file__).with_name("audit_ycb_frozen_evaluation.py"),
        Path(__file__).with_name("serve_graspxl_evaluation.py"),
        Path(__file__).with_name("serve_frozen_evaluation.py"),
    ]
    for path in scripts:
        shutil.copy2(path, source / path.name)
    for original, name in [
        (args.checkpoint, "teacher.pt"),
        (args.config, "configuration.toml"),
        (args.prior, "position_prior.npz"),
    ]:
        shutil.copy2(original, root / name)
    manifest_path = args.data_root.resolve() / "graspxl/manifest.json"
    shutil.copy2(manifest_path, root / "source_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    entries = {r["id"]: r for r in manifest["objects"] if r.get("mesh")}
    objects = sorted(args.objects or entries)
    if len(objects) != len(set(objects)) or not set(objects) <= set(entries):
        raise ValueError("Unknown or duplicate GraspXL object")
    trials = core.trials_for(objects, [1.0], 1, args.seed)
    for trial in trials:
        entry = entries[trial["object_id"]]
        trial.update(size_group=entry["size_group"], mesh_sha256=entry["mesh_sha256"])
    checkpoint = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    if checkpoint["kind"] != "teacher":
        raise ValueError("Teacher checkpoint required")
    state = json.loads(args.runtime_state.read_text())
    tool = args.tool_path.resolve()
    protocol = dict(
        schema=1,
        dataset="graspxl",
        objects=objects,
        scales=[1.0],
        repeats=1,
        base_seed=args.seed,
        workers=args.workers,
        data_root=str(args.data_root.resolve()),
        checkpoint_progress=checkpoint["progress"],
        checkpoint_sha256=core.digest(root / "teacher.pt"),
        dataset_manifest_sha256=core.digest(manifest_path),
        selection=manifest["selection"],
        source_commit=args.source_commit,
        runtime_root=state["workspace"],
        runtime_files_sha256=state["expected_source_hashes"],
        tool_path=str(tool),
        tool_files_sha256={
            name: core.digest(tool / name)
            for name in [
                "coacd/__init__.py",
                "coacd/lib_coacd.so",
                "coacd-1.0.7.dist-info/METADATA",
            ]
        },
        coacd_threshold=0.05,
        coacd_timeout_seconds=900,
        support_maximum_seconds_per_orientation=30.0,
        support_search="first stable of seven fixed source-frame orientations; "
        "independent of grasp outcome",
        support_acceptance="original 2s/.5mm/.5deg window plus 2s natural continuation; "
        "table contact only",
        pose_randomization="prepared support face; yaw uniform +/-pi; xy uniform +/-3cm",
        physical_randomization="nominal mass/gain/speed, fixed palm offset, "
        "no injected disturbance",
        policy_mode="deterministic online frozen teacher",
        backend="CPU MuJoCo reference",
        evaluation_seconds=30.0,
        continuous_hold_seconds=2.0,
        goal_tolerance_m=0.1,
        stop_after_first_success=True,
        arm_control="unchanged original",
        failed_initializations="retain predeclared slot as error; never replace object or seed",
        paper_exact_object_list_and_sampling_unknown=True,
        per_attempt_metric="not claimed: author attempt segmentation unpublished",
        trials_sha256=core.json_digest(trials),
        pilot=bool(args.objects),
    )
    files = [
        root / "teacher.pt",
        root / "configuration.toml",
        root / "position_prior.npz",
        root / "source_manifest.json",
        *source.glob("*.py"),
    ]
    protocol["frozen_files_sha256"] = {str(p.relative_to(root)): core.digest(p) for p in files}
    protocol["identity_sha256"] = core.json_digest(protocol)
    atomic_json(root / "protocol.json", protocol)
    atomic_json(root / "trials.json", trials)
    (root / "phases").mkdir()
    validate_protocol(root, protocol, trials)
    publish(root, protocol, trials, [], "prepared", time.monotonic())
    print(json.dumps(dict(output=str(root), objects=len(objects), planned=len(trials))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["prepare", "run"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--runtime-state", type=Path)
    parser.add_argument("--tool-path", type=Path)
    parser.add_argument("--source-commit", default="uncommitted diagnostic")
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261101)
    args = parser.parse_args()
    if args.kind == "prepare":
        if not all(
            [
                args.checkpoint,
                args.config,
                args.prior,
                args.data_root,
                args.runtime_state,
                args.tool_path,
            ]
        ):
            parser.error(
                "Prepare requires checkpoint, config, prior, data-root, runtime-state and tool-path"
            )
        if args.workers < 1:
            parser.error("Positive workers required")
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
