"""Frozen student evaluation in the exact completed teacher benchmark scenes.

Only the selected student's MLP produces actions. The reference teacher payload
validates the unchanged physical/controller interface; its network is never built
or queried. Training modules and their frozen source manifests stay unchanged.
"""

import argparse
import concurrent.futures
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit

from boya_blind_grasp.fingertip_force import cpu_fingertip_force, observation_contract
from boya_blind_grasp.learning import load_checkpoint
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.student_distillation import (
    DistilledStudent,
    durable_json,
    read_student_checkpoint,
    state_fingerprint,
    sync_directory,
)
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from scripts import evaluate_graspxl_frozen as graspxl
from scripts import evaluate_ycb_frozen as core
from scripts import serve_frozen_evaluation as dashboard
from scripts.evaluate_paired_teacher import initial_difference

ORIGINAL_PREPARE_ASSETS = graspxl.prepare_assets


class EvaluationObservations:
    """One-world equivalent of the training StudentObservations adapter."""

    def __init__(self, env, contract):
        self.env, self.contract = env, contract
        self.force_n = np.zeros((5, 3), dtype=np.float32)
        self.history = np.zeros((5, 15), dtype=np.float32)
        self.advance(reset=True)

    def advance(self, *, reset=False):
        if self.contract["mode"] == "proprio":
            return
        self.force_n = cpu_fingertip_force(self.env.model, self.env.data)
        if not np.isfinite(self.force_n).all():
            raise FloatingPointError("Non-finite fingertip force")
        current = self.force_n.reshape(15) / self.contract["force"]["scale_n"]
        if reset:
            self.history[:] = current
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = current

    def feature(self):
        mode = self.contract["mode"]
        if mode == "force_only":
            result = self.history.ravel().copy()
        else:
            # Read only the deployable joint history, never privileged observations.
            result = self.env.history.observation()
            if mode == "fingertip_force":
                result = np.concatenate((result, self.history.ravel()))
        if result.shape != (self.contract["input_size"],) or not np.isfinite(result).all():
            raise ValueError("Student input shape or finite-value check failed")
        return result


def checkpoint_contract(student, teacher, teacher_sha):
    if teacher["kind"] != "teacher" or student["kind"] != "student":
        raise ValueError("Completed teacher and student checkpoints required")
    if any(c["progress"]["iterations"] != 2000 for c in (student, teacher)):
        raise ValueError("Completed update-2000 policies required")
    if student["teacher_sha256"] != teacher_sha:
        raise ValueError("Student was distilled from another teacher")
    configs = [copy.deepcopy(c["configuration"]) for c in (student, teacher)]
    # This is a file location; actual PCA arrays and beta are compared below.
    for config in configs:
        config["prior"].pop("path", None)
    if configs[0] != configs[1]:
        raise ValueError("Student training configuration differs from reference teacher")
    assets = [{k: v for k, v in c["assets"].items() if k != "fingerprint"}
              for c in (student, teacher)]
    if assets[0] != assets[1]:
        raise ValueError("Student physical assets differ from reference teacher")
    for key in ("mode", "beta"):
        if student["prior"].get(key) != teacher["prior"].get(key):
            raise ValueError("PCA mode or beta differs")
    for key in ("mean", "basis"):
        if not np.array_equal(student["prior"][key], teacher["prior"][key]):
            raise ValueError("PCA arrays differ")
    interface = student["interface"]
    if (interface["actions"] != 17 or interface["finger_joints"] != list(FINGER_JOINTS)
            or interface["contact_links"] != teacher["interface"]["contact_links"]):
        raise ValueError("Student action/hand interface differs")
    contract = student["observation_contract"]
    scale = contract["force"]["scale_n"] if contract["force"] else 10.0
    if contract != observation_contract(contract["mode"], scale):
        raise ValueError("Unknown student observation contract")
    if interface["student_input"] != contract["input_size"]:
        raise ValueError("Student input width differs")
    policy = DistilledStudent(contract["input_size"])
    policy.load_state_dict(student["model"], strict=True)
    return dict(
        exact_source_teacher=True, configuration_equal_except_prior_file_location=True,
        physical_assets_equal_except_path_dependent_xml_fingerprint=True,
        actual_environment_validated_by_original_loader=True,
        pca_arrays_equal=True, teacher_network_never_constructed=True,
        observation_contract=contract,
    )


def verify_compiled_models(paths, student, teacher):
    reports = [(Path(path), json.loads(Path(path).read_text())) for path in paths]
    fingerprints = {report["asset_fingerprint"] for _, report in reports}
    if not {student["assets"]["fingerprint"], teacher["assets"]["fingerprint"]} <= fingerprints:
        raise ValueError("Compiled reports do not cover both checkpoint fingerprints")
    reference = reports[0][1]
    for _, report in reports:
        if (report["fields"] != reference["fields"]
                or report["options"] != reference["options"]
                or report["workspace_normalized_xml_sha256"]
                != reference["workspace_normalized_xml_sha256"]):
            raise ValueError("Compiled physical models differ")
    return dict(
        fields_checked=len(reference["fields"]), solver_options_equal=True,
        workspace_normalized_xml_sha256=reference["workspace_normalized_xml_sha256"],
        fingerprints=sorted(fingerprints),
    )


def validate(root):
    root = Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    identity = {k: v for k, v in protocol.items() if k != "identity_sha256"}
    if core.json_digest(identity) != protocol["identity_sha256"]:
        raise ValueError("Student evaluation protocol changed")
    if core.json_digest(trials) != protocol["trials_sha256"]:
        raise ValueError("Student trial schedule changed")
    for name, expected in protocol["frozen_files_sha256"].items():
        if core.digest(root / name) != expected:
            raise ValueError(f"Frozen evaluation input changed: {name}")
    for name, expected in protocol["runtime_files_sha256"].items():
        if core.digest(Path(protocol["runtime_root"]) / name) != expected:
            raise ValueError(f"Runtime source changed: {name}")
    manifest = Path(protocol["data_root"]) / protocol["dataset"] / "manifest.json"
    if core.digest(manifest) != protocol["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest changed")
    student = read_student_checkpoint(root / "student.pt")
    teacher = torch.load(root / "reference_teacher.pt", map_location="cpu", weights_only=False)
    proof = checkpoint_contract(student, teacher, protocol["reference_checkpoint_sha256"])
    model_proof = verify_compiled_models(
        [root / name for name in protocol["compiled_model_reports"]], student, teacher)
    if model_proof != protocol["compiled_model_equivalence"]:
        raise ValueError("Compiled model equivalence proof changed")
    if proof != protocol["student_compatibility"]:
        raise ValueError("Student compatibility contract changed")
    return protocol, trials, student


def validate_environment(path, env, *, require_same_assets=True):
    root = core.WORKER["root"]
    if Path(path).resolve() != (root / "teacher.pt").resolve():
        raise ValueError("Unexpected reference-loader path")
    # GraspXL's original environment validation calls this hook. No teacher acts.
    load_checkpoint(root / "reference_teacher.pt", env,
                    require_same_assets=require_same_assets)
    return core.WORKER["checkpoint"]


def initialize_worker(output):
    torch.set_num_threads(1)
    try:
        os.nice(10)
    except OSError:
        pass
    root = Path(output)
    protocol, _, checkpoint = validate(root)
    policy = DistilledStudent(checkpoint["interface"]["student_input"])
    policy.load_state_dict(checkpoint["model"], strict=True)
    policy.eval().requires_grad_(False)
    core.WORKER.clear()
    core.WORKER.update(
        root=root, protocol=protocol, checkpoint=checkpoint, policy=policy,
        model_digest=state_fingerprint(policy), cache=None, validated=False,
        reference_results=json.loads((root / "reference_results.json").read_text()),
    )
    if protocol["dataset"] == "graspxl":
        manifest = json.loads((root / "source_manifest.json").read_text())
        core.WORKER["source_entries"] = {row["id"]: row for row in manifest["objects"]}
    install_hooks()


def durable_trace(path, rows):
    temporary = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{key: np.asarray([r[key] for r in rows]) for key in rows[0]})
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)
    return core.digest(path)


def run_trial(trial):
    state = core.WORKER
    root, policy = state["root"], state["policy"]
    directory = root / "episodes" / trial["trial_id"]
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    base = dict(**trial, protocol_sha256=state["protocol"]["identity_sha256"],
                checkpoint_sha256=state["protocol"]["checkpoint_sha256"])
    trace, initial = [], None
    first_success = None
    max_hold = max_lift = max_wrist = total_return = 0.0
    closest = None
    try:
        cached = state["cache"]
        if cached is None or cached[0] != trial["object_id"]:
            config = load_config(root / "configuration.toml")
            config["prior"]["path"] = str(root / "position_prior.npz")
            bank = ObjectBank(Path(state["protocol"]["data_root"]), config,
                              object_ids=[trial["object_id"]], scales=state["protocol"]["scales"])
            env = PaperTaskEnv(bank, evaluation=True, seed=0)
            expected = {(x["id"], float(x["scale"])): x["source_sha256"]
                        for x in state["checkpoint"]["assets"]["objects"]}
            for entry in bank.metadata["objects"]:
                if expected[(entry["id"], float(entry["scale"]))] != entry["source_sha256"]:
                    raise ValueError("YCB evaluation asset differs from student training")
            if not state["validated"]:
                validate_environment(root / "teacher.pt", SimpleNamespace(
                    device=torch.device("cpu"), config=config, bank=bank,
                    index=env.index, prior=env.prior), require_same_assets=False)
                state["validated"] = True
            state["cache"] = (trial["object_id"], bank, env)
        else:
            _, bank, env = cached
        variant = next(i for i, v in enumerate(bank.variants) if v.scale == trial["scale"])
        if trial["randomize_pose"]:
            core.reset_pose_only(env, trial["seed"], variant)
        else:
            env.reset(seed=trial["seed"], variant=variant, randomize=False)
        observation = EvaluationObservations(env, state["checkpoint"]["observation_contract"])
        initial = dict(
            object_pose=env.data.qpos[env.index.object_qpos:env.index.object_qpos + 7].tolist(),
            goal=env.goal.tolist(), rest_height=env.rest_height,
            mass_multiplier=env.mass_multiplier, gain_multiplier=env.gain_multiplier,
            speed_multiplier=env.speed_multiplier, settling_steps=env.settling_steps,
            finger_q=env.data.qpos[env.index.finger_qpos].tolist(),
            finger_qcmd=env.finger_target.q.tolist(), force_n=observation.force_n.tolist(),
        )
        # Compare immediately, before any action; a differing scene aborts the run.
        initial_difference(dict(status="valid", initial=initial),
                           state["reference_results"][trial["trial_id"]])
        assert env.evaluation and env.task["evaluation_seconds"] == 30.0
        assert env.task["hold_seconds"] == 2.0 and env.task["goal_tolerance"] == 0.1
        limits = torch.tensor(env.index.finger_limits, dtype=torch.float32)
        original_goal, baseline_attempts = env.goal.copy(), env.attempts

        def observe(e):
            nonlocal first_success, max_hold, max_lift
            max_hold = max(max_hold, e.hold_time)
            max_lift = max(max_lift, float(e.data.qpos[e.index.object_qpos + 2] - e.rest_height))
            if e.success and first_success is None:
                first_success = e.physics_steps * e.task["physics_dt"]

        with torch.inference_mode():
            for _ in range(math.ceil(30 / env.policy_dt)):
                feature = observation.feature()
                raw = policy(torch.from_numpy(feature)[None])[0]
                action = decode_action(raw, limits)
                sent = action.numpy().copy()
                _, reward, terminated, truncated, info = env.step(sent, observer=observe)
                observation.advance()
                assert np.array_equal(sent, action.numpy())
                assert np.array_equal(env.goal, original_goal)
                assert not np.any(env.data.xfrc_applied)
                assert not np.any(env.data.qfrc_applied[
                    env.index.object_dof:env.index.object_dof + 6])
                position = env.data.qpos[env.index.object_qpos:env.index.object_qpos + 3].copy()
                distance = float(np.linalg.norm(position - env.goal))
                closest = distance if closest is None else min(closest, distance)
                total_return += float(reward)
                max_wrist = max(max_wrist, float(info["wrist_limit_violation_rad"]))
                trace.append(dict(
                    time=env.elapsed, qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                    action=sent, student_observation=feature.copy(),
                    raw_policy_mean=raw.numpy().copy(), object=position, engaged=env.engaged,
                    phase=info["phase"], hold_time=env.hold_time, success=env.success,
                    finger_q=env.data.qpos[env.index.finger_qpos].copy(),
                    finger_qcmd=env.finger_target.q.copy(), force_n=observation.force_n.copy(),
                ))
                if env.success or terminated or truncated:
                    break
        if state_fingerprint(policy) != state["model_digest"]:
            raise AssertionError("Frozen student parameters changed")
        assert all(p.grad is None and not p.requires_grad for p in policy.parameters())
        reason = ("success" if env.success else
                  {0: "time_limit", 1: "fallen", 2: "unreachable"}[env.failure_reason])
        result = dict(
            **base, status="valid", success=bool(env.success), end_reason=reason,
            simulated_seconds=env.elapsed, first_success_seconds=first_success,
            maximum_hold_seconds=max_hold, maximum_object_lift_m=max_lift,
            minimum_goal_distance_m=closest, episode_return=total_return,
            score_lift_switches=env.attempts - baseline_attempts,
            maximum_wrist_overrun_deg=float(np.rad2deg(max(0.0, max_wrist))),
            initial=initial, action_finger_limits=np.asarray(env.index.finger_limits).tolist(),
            frozen_parameter_sha256=state["model_digest"],
            paired_initial_pose_and_goal_equal=True,
            executed_policy="student", student_mode=observation.contract["mode"],
        )
    except ResetNotSettledError as error:
        state["cache"] = None
        result = dict(**base, status="initialization_error", success=None,
                      error=str(error), initial=initial)
    except (FloatingPointError, RuntimeError) as error:
        state["cache"] = None
        result = dict(**base, status="simulation_error", success=None,
                      error=str(error), initial=initial)
    if trace:
        result["trajectory_sha256"] = durable_trace(directory / "trajectory.npz", trace)
    result["wall_seconds"] = time.monotonic() - started
    durable_json(directory / "result.json", result)
    if state["protocol"]["dataset"] == "ycb":
        durable_json(root / "completed" / (trial["trial_id"] + ".json"), result)
    return result


def reused_assets(trial):
    root = core.WORKER["root"]
    if not (root / "assets" / trial["object_id"] / "prepared.json").is_file():
        raise ValueError("Verified reference assets missing; regeneration is forbidden")
    return ORIGINAL_PREPARE_ASSETS(trial)


def install_hooks():
    core.initialize_worker = graspxl.initialize_worker = initialize_worker
    core.run_trial = run_trial
    core.validate_protocol = graspxl.validate_protocol = lambda root, *_: validate(root)
    graspxl.load_checkpoint = validate_environment
    graspxl.prepare_assets = reused_assets
    core.atomic_json = graspxl.atomic_json = durable_json


def prepare(args):
    baseline, root = args.baseline.resolve(), args.output.resolve()
    original = json.loads((baseline / "protocol.json").read_text())
    status = json.loads((baseline / "status.json").read_text())
    if status["state"] != "complete" or status["trajectory_audit"] != "passed":
        raise ValueError("Completed, fully audited teacher reference required")
    checkpoint = read_student_checkpoint(args.checkpoint)
    teacher = torch.load(baseline / "teacher.pt", map_location="cpu", weights_only=False)
    proof = checkpoint_contract(checkpoint, teacher, original["checkpoint_sha256"])
    validator = (graspxl.validate_protocol if original["dataset"] == "graspxl"
                 else core.validate_protocol)
    validator(baseline, original, json.loads((baseline / "trials.json").read_text()))
    model_proof = verify_compiled_models(args.model_audits, checkpoint, teacher)
    root.mkdir(parents=True, exist_ok=False)
    model_reports = []
    for number, path in enumerate(args.model_audits):
        name = f"model_reports/compiled_{number}.json"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, root / name)
        model_reports.append(name)
    source = root / "run_source/scripts"
    source.mkdir(parents=True)
    for name in ["evaluate_students_frozen.py", "evaluate_paired_teacher.py",
                 "evaluate_ycb_frozen.py", "evaluate_graspxl_frozen.py",
                 "serve_frozen_evaluation.py", "serve_graspxl_evaluation.py",
                 "audit_ycb_frozen_evaluation.py", "audit_graspxl_frozen.py"]:
        shutil.copy2(Path(__file__).with_name(name), source / name)
    (source / "__init__.py").write_text("")
    for origin, name in [
        (args.checkpoint, "student.pt"),
        (args.checkpoint.with_suffix(args.checkpoint.suffix + ".sha256.json"),
         "student.pt.sha256.json"),
        (baseline / "teacher.pt", "reference_teacher.pt"),
        (baseline / "protocol.json", "reference_protocol.json"),
        (baseline / "configuration.toml", "configuration.toml"),
        (baseline / "position_prior.npz", "position_prior.npz"),
    ]:
        shutil.copy2(origin, root / name)
    trials = json.loads((baseline / "trials.json").read_text())
    if args.trial_ids:
        trials = [t for t in trials if t["trial_id"] in args.trial_ids]
        if len(trials) != len(set(args.trial_ids)):
            raise ValueError("Unknown pilot trial ID")
        durable_json(root / "trials.json", trials)
    else:
        shutil.copy2(baseline / "trials.json", root / "trials.json")
    references = {
        trial["trial_id"]: core.existing_result(
            baseline / "episodes" / trial["trial_id"] / "result.json", trial, original)
        for trial in trials
    }
    durable_json(root / "reference_results.json", references)
    if original["dataset"] == "graspxl":
        shutil.copy2(baseline / "source_manifest.json", root / "source_manifest.json")
    # Pin the current student runtime; all previous training manifests remain untouched.
    workspace = Path(__file__).resolve().parents[1]
    runtime = {str(p.relative_to(workspace)): core.digest(p)
               for p in sorted((workspace / "src").rglob("*.py"))}
    for path in source.glob("*.py"):
        original_path = workspace / "scripts" / path.name
        if original_path.is_file():
            runtime[str(original_path.relative_to(workspace))] = core.digest(original_path)
    protocol = copy.deepcopy(original)
    for key in ("identity_sha256", "source_sha256", "frozen_files_sha256"):
        protocol.pop(key, None)
    protocol.update(
        policy_kind="student", policy_mode="deterministic frozen student MLP",
        checkpoint_sha256=core.digest(root / "student.pt"),
        checkpoint_progress=checkpoint["progress"], workers=args.workers,
        source_commit=args.source_commit, runtime_root=str(workspace),
        runtime_files_sha256=runtime, trials_sha256=core.json_digest(trials),
        pilot=bool(args.trial_ids), student_compatibility=proof,
        reference_run=str(baseline), reference_protocol_sha256=original["identity_sha256"],
        reference_checkpoint_sha256=original["checkpoint_sha256"],
        trial_schedule_byte_identical=not args.trial_ids,
        observation_contract=checkpoint["observation_contract"],
        compiled_model_reports=model_reports, compiled_model_equivalence=model_proof,
    )
    protocol["frozen_files_sha256"] = {
        str(p.relative_to(root)): core.digest(p) for p in sorted(root.rglob("*")) if p.is_file()
    }
    protocol["identity_sha256"] = core.json_digest(protocol)
    durable_json(root / "protocol.json", protocol)
    (root / "completed").mkdir()
    (root / "phases").mkdir()
    reused_valid = reused_errors = 0
    if original["dataset"] == "graspxl":
        def reuse(trial):
            result = references[trial["trial_id"]]
            if result["status"] != "valid":
                inherited = dict(
                    result, protocol_sha256=protocol["identity_sha256"],
                    checkpoint_sha256=protocol["checkpoint_sha256"],
                    reused_preparation_error=True,
                    reference_protocol_sha256=original["identity_sha256"],
                )
                durable_json(root / "completed" / (trial["trial_id"] + ".json"), inherited)
                durable_json(root / "episodes" / trial["trial_id"] / "result.json", inherited)
                graspxl.phase(root, trial, "asset_error", reused=True)
                return 0, 1
            previous = baseline / "assets" / trial["object_id"]
            receipt_path = previous / "prepared.json"
            if core.digest(receipt_path) != result["asset_receipt_sha256"]:
                raise ValueError("Reference GraspXL asset receipt changed")
            receipt = json.loads(receipt_path.read_text())
            if receipt["protocol_sha256"] != original["identity_sha256"]:
                raise ValueError("Reference GraspXL preparation protocol changed")
            for name, expected in receipt["files_sha256"].items():
                if core.digest(previous / name) != expected:
                    raise ValueError("Reference collision/support asset changed")
            destination = root / "assets" / trial["object_id"]
            destination.mkdir(parents=True)
            (destination / "proxies").symlink_to(previous / "proxies", target_is_directory=True)
            shutil.copy2(previous / "support_catalog.json", destination / "support_catalog.json")
            receipt.update(protocol_sha256=protocol["identity_sha256"], reused_from=dict(
                run=str(baseline), receipt_sha256=core.digest(receipt_path)))
            durable_json(destination / "prepared.json", receipt)
            return 1, 0
        if len({t["object_id"] for t in trials}) != len(trials):
            raise ValueError("GraspXL asset reuse requires one predeclared slot per object")
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            reused = list(pool.map(reuse, trials))
        reused_valid = sum(pair[0] for pair in reused)
        reused_errors = sum(pair[1] for pair in reused)
    validate(root)
    records = [json.loads(p.read_text()) for p in (root / "completed").glob("*.json")]
    publisher = graspxl.publish if original["dataset"] == "graspxl" else core.publish
    publisher(root, protocol, trials, records, "prepared", time.monotonic())
    durable_json(root / "student_preflight.json", dict(
        trials=len(trials), reused_valid_assets=reused_valid, reused_asset_errors=reused_errors,
        checkpoint_sha256=protocol["checkpoint_sha256"], compatibility=proof,
        trials_byte_identical=(root / "trials.json").read_bytes()
        == (baseline / "trials.json").read_bytes(),
    ))
    print(json.dumps(dict(output=str(root), planned=len(trials),
                          reused_assets=reused_valid, preserved_asset_errors=reused_errors)))


def expected_features(data, initial, contract):
    """Rebuild every student input from saved physical samples and qcmd, no MLP."""
    from boya_blind_grasp.observations import JointHistory

    joints = JointHistory()
    joints.reset(initial["finger_q"], initial["finger_qcmd"])
    force = np.repeat(np.asarray(initial["force_n"], dtype=np.float32)[None], 5, axis=0)
    rows = []
    for i in range(len(data["time"])):
        scaled = force.reshape(75) / (contract["force"]["scale_n"] if contract["force"] else 1)
        mode = contract["mode"]
        feature = (scaled.copy() if mode == "force_only" else joints.observation())
        if mode == "fingertip_force":
            feature = np.concatenate((feature, scaled))
        rows.append(feature)
        joints.append(data["finger_q"][i], data["finger_qcmd"][i])
        force[:-1] = force[1:]
        force[-1] = data["force_n"][i]
    return np.asarray(rows)


def audit(root, report_path):
    torch.set_num_threads(1)
    protocol, trials, checkpoint = validate(root)
    policy = DistilledStudent(checkpoint["interface"]["student_input"])
    policy.load_state_dict(checkpoint["model"])
    policy.eval().requires_grad_(False)
    fingerprint = state_fingerprint(policy)
    references = json.loads((root / "reference_results.json").read_text())
    records, rows = [], []
    assets_checked = 0
    for trial in trials:
        path = root / "completed" / (trial["trial_id"] + ".json")
        if not path.exists():
            continue
        result = core.existing_result(path, trial, protocol)
        episode = root / "episodes" / trial["trial_id"]
        if (episode / "result.json").read_bytes() != path.read_bytes():
            raise ValueError("Completed receipt and result differ")
        records.append(result)
        if result["status"] != "valid":
            if result.get("reused_preparation_error"):
                assert references[trial["trial_id"]]["status"] != "valid"
            continue
        initial_difference(result, references[trial["trial_id"]])
        assert result["executed_policy"] == "student"
        assert result["frozen_parameter_sha256"] == fingerprint
        assert core.digest(episode / "trajectory.npz") == result["trajectory_sha256"]
        with np.load(episode / "trajectory.npz", allow_pickle=False) as saved:
            data = {k: saved[k] for k in saved.files}
        for value in data.values():
            if value.dtype.kind in "fiu":
                assert np.isfinite(value).all()
        assert np.all(np.diff(data["time"]) > 0) and data["time"][-1] <= 30.084 + 1e-9
        assert bool(data["success"].any()) == result["success"]
        expected = expected_features(data, result["initial"], checkpoint["observation_contract"])
        assert np.array_equal(expected, data["student_observation"])
        predictions = []
        with torch.inference_mode():
            # Match the online one-sample GEMV; batching can change roundoff.
            for feature in torch.from_numpy(expected):
                predictions.append(policy(feature[None])[0].numpy().copy())
        prediction_error = float(np.max(np.abs(np.asarray(predictions) - data["raw_policy_mean"])))
        assert prediction_error == 0.0
        limits = np.asarray(result["action_finger_limits"], dtype=np.float32)
        raw = data["raw_policy_mean"]
        decoded = np.concatenate((limits[:, 0] + (np.tanh(raw[:, :16]) + 1) * 0.5
                                  * (limits[:, 1] - limits[:, 0]), expit(raw[:, 16:])), axis=-1)
        decode_error = float(np.max(np.abs(decoded - data["action"])))
        assert decode_error < 2e-6
        distance = np.linalg.norm(data["object"] - result["initial"]["goal"], axis=-1)
        assert abs(distance.min() - result["minimum_goal_distance_m"]) < 1e-9
        if result["success"]:
            assert result["maximum_hold_seconds"] >= 2.0
            assert result["first_success_seconds"] <= 30.0 and distance.min() < 0.1
        else:
            assert result["first_success_seconds"] is None
            assert result["end_reason"] in ("time_limit", "fallen", "unreachable")
        if protocol["dataset"] == "graspxl":
            destination = root / "assets" / trial["object_id"]
            receipt_path = destination / "prepared.json"
            assert core.digest(receipt_path) == result["asset_receipt_sha256"]
            receipt = json.loads(receipt_path.read_text())
            assert receipt["protocol_sha256"] == protocol["identity_sha256"]
            assert receipt["source_mesh_sha256"] == trial["mesh_sha256"]
            for name, sha in receipt["files_sha256"].items():
                assert core.digest(destination / name) == sha
            support = receipt["support"]
            assert support["observed_stable_seconds"] >= 4.0
            assert support["maximum_window_position_excursion_m"] <= 0.0005 + 1e-12
            assert support["maximum_window_rotation_excursion_rad"] <= np.deg2rad(.5) + 1e-9
            assert support["object_table_contacts"] > 0
            assets_checked += 1
        rows.append(dict(trial_id=trial["trial_id"], input_history_max_error=0.0,
                         online_student_max_error=prediction_error,
                         independently_decoded_action_max_error=decode_error,
                         paired_initial_pose_and_goal_equal=True, success=result["success"]))
    report = dict(
        protocol_sha256=protocol["identity_sha256"], completed=len(records),
        planned=len(trials), valid_traces_replayed=len(rows), valid_assets_checked=assets_checked,
        all_trials_complete=len(records) == len(trials),
        paired_initial_poses_and_goals_equal=len(rows),
        model_unchanged=state_fingerprint(policy) == fingerprint,
        teacher_network_never_constructed=True, rows=rows,
    )
    durable_json(report_path, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
    return report


def run(root):
    protocol, _, _ = validate(root)
    install_hooks()
    runner = graspxl.run if protocol["dataset"] == "graspxl" else core.run
    runner(argparse.Namespace(output=root))


def driver(root):
    for mode in ("run", "audit"):
        code = subprocess.run([sys.executable, "-u", "-m", "scripts.evaluate_students_frozen",
                               mode, "--output", str(root)], check=False).returncode
        if code or mode == "audit":
            status = json.loads((root / "status.json").read_text())
            status["trajectory_audit"] = "passed" if code == 0 else "failed"
            status["trajectory_audit_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
            durable_json(root / "status.json", status)
        if code:
            raise SystemExit(code)


def serve(root, port):
    protocol, _, _ = validate(root)
    mode = protocol["observation_contract"]["mode"]
    label = {"proprio": "A 纯关节", "fingertip_force": "B 关节＋指尖三维力",
             "force_only": "C 纯指尖三维力"}[mode]
    title = f'{protocol["dataset"].upper()} {label}学生评测'
    page = dashboard.PAGE.replace("YCB 冻结教师评估", title)
    page = page.replace("第2000更新教师", "第2000更新冻结学生")
    page = page.replace("GPU上的多姿态训练继续运行。", "三组均已完成训练；与教师使用相同场景。")
    page = page.replace("这是本项目教师评估", "这是本项目学生评测")
    if protocol["dataset"] == "graspxl":
        page = page.replace("79种物体 × 3个尺度 × 5次随机摆放。",
                            "固定3028对象名单；原23个资产错误保留。")
    dashboard.PAGE = page
    ThreadingHTTPServer(("0.0.0.0", port), partial(dashboard.Handler, root=root)).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "audit", "driver", "serve"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-commit", default="uncommitted")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--trial-ids", nargs="+")
    parser.add_argument("--model-audits", type=Path, nargs="+")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        if not args.baseline or not args.checkpoint or not args.model_audits or args.workers < 1:
            parser.error("prepare requires baseline, checkpoint, model-audits and positive workers")
        prepare(args)
    elif args.mode == "run":
        run(root)
    elif args.mode == "audit":
        audit(root, root / "final_trajectory_audit.json")
    elif args.mode == "serve":
        serve(root, args.port)
    else:
        driver(root)


if __name__ == "__main__":
    main()
