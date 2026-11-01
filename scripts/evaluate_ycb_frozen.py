"""Balanced, resumable YCB evaluation of an actual frozen teacher.

CPU reference backend, original arm and physical controller, pose-only reset
randomization, 30-second windows and the production continuous hold criterion.
No scripted hand actions or engagement/score overrides are used.
"""

import argparse
import concurrent.futures
import copy
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from boya_blind_grasp.learning import load_checkpoint
from boya_blind_grasp.networks import Teacher, decode_action
from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from boya_blind_grasp.training_dashboard import atomic_json

WORKER = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_protocol(root, protocol, trials):
    identity = {k: v for k, v in protocol.items() if k != "identity_sha256"}
    if json_digest(identity) != protocol["identity_sha256"]:
        raise ValueError("Evaluation protocol changed")
    for name, key in (
        ("teacher.pt", "checkpoint_sha256"),
        ("configuration.toml", "config_sha256"),
        ("position_prior.npz", "prior_sha256"),
        ("run_source/evaluate_ycb_frozen.py", "source_sha256"),
    ):
        if digest(root / name) != protocol[key]:
            raise ValueError(f"Frozen evaluation file changed: {name}")
    if json_digest(trials) != protocol["trials_sha256"]:
        raise ValueError("Evaluation trial schedule changed")
    manifest = Path(protocol["data_root"]) / "ycb/manifest.json"
    if digest(manifest) != protocol["dataset_manifest_sha256"]:
        raise ValueError("Evaluation dataset manifest changed")
    for name, expected in protocol.get("runtime_files_sha256", {}).items():
        if digest(Path(protocol["runtime_root"]) / name) != expected:
            raise ValueError(f"Training runtime source changed: {name}")


def existing_result(path, trial, protocol):
    result = json.loads(path.read_text())
    if (
        result["protocol_sha256"] != protocol["identity_sha256"]
        or result["checkpoint_sha256"] != protocol["checkpoint_sha256"]
        or any(result[k] != trial[k] for k in trial)
    ):
        raise ValueError("Resume record belongs to another protocol or trial")
    return result


def policy_digest(policy):
    h = hashlib.sha256()
    for name, value in policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def trials_for(objects, scales, repeats, seed):
    rows = []
    for repeat in range(repeats):
        for object_index, object_id in enumerate(sorted(objects)):
            for scale_index, scale in enumerate(scales):
                trial_seed = int(
                    np.random.SeedSequence(
                        [seed, repeat, object_index, scale_index]
                    ).generate_state(1)[0]
                )
                rows.append(
                    dict(
                        trial_id=f"r{repeat:02d}_o{object_index:03d}_s{scale:g}",
                        object_id=object_id,
                        scale=float(scale),
                        repeat=repeat,
                        seed=trial_seed,
                        randomize_pose=True,
                    )
                )
    return rows


def reset_pose_only(env, seed, variant):
    """Enable pose sampling during reset; restore the 30s evaluation flag before action."""
    if not env.evaluation:
        raise ValueError("Pose-only reset requires an evaluation environment")
    env.randomization = copy.deepcopy(env.config["randomization"])
    for key in ("mass_multiplier", "gain_multiplier", "speed_multiplier"):
        env.randomization[key] = [1.0, 1.0]
    env.randomization["palm_offset_halfwidth"] = [0.0, 0.0, 0.0]
    env.randomization["roll_pitch_halfwidth"] = 0.0
    env.evaluation = False
    try:
        env.reset(seed=seed, variant=variant, randomize=True)
    finally:
        env.evaluation = True
    assert env.mass_multiplier == env.gain_multiplier == env.speed_multiplier == 1.0
    assert env.reset_ready


def initialize_worker(output):
    torch.set_num_threads(1)
    try:
        os.nice(10)
    except OSError:
        pass
    root = Path(output)
    protocol = json.loads((root / "protocol.json").read_text())
    if digest(root / "teacher.pt") != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    cp = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    policy = Teacher(cp["interface"]["contact_links"]).eval().requires_grad_(False)
    policy.load_state_dict(cp["model"])
    WORKER.update(
        root=root,
        protocol=protocol,
        checkpoint=cp,
        policy=policy,
        model_digest=policy_digest(policy),
        cache=None,
        validated=False,
    )


def run_trial(trial):
    s = WORKER
    root, policy = s["root"], s["policy"]
    directory = root / "episodes" / trial["trial_id"]
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    base = dict(
        **trial,
        protocol_sha256=s["protocol"]["identity_sha256"],
        checkpoint_sha256=s["protocol"]["checkpoint_sha256"],
    )
    trace = []
    env = None
    initial = None
    first_success = None
    max_lift = max_hold = max_wrist = 0.0
    closest = None
    total_return = 0.0
    try:
        cached = s["cache"]
        if cached is None or cached[0] != trial["object_id"]:
            config = load_config(root / "configuration.toml")
            config["prior"]["path"] = str(root / "position_prior.npz")
            bank = ObjectBank(
                Path(s["protocol"]["data_root"]),
                config,
                object_ids=[trial["object_id"]],
                scales=s["protocol"]["scales"],
            )
            env = PaperTaskEnv(bank, evaluation=True, seed=0)
            expected = {
                (x["id"], float(x["scale"])): x["source_sha256"]
                for x in s["checkpoint"]["assets"]["objects"]
            }
            for x in bank.metadata["objects"]:
                if expected[(x["id"], float(x["scale"]))] != x["source_sha256"]:
                    raise ValueError("Evaluation object differs from frozen training asset")
            if not s["validated"]:
                adapter = SimpleNamespace(
                    device=torch.device("cpu"),
                    config=config,
                    bank=bank,
                    index=env.index,
                    prior=env.prior,
                )
                load_checkpoint(root / "teacher.pt", adapter, require_same_assets=False)
                s["validated"] = True
            s["cache"] = (trial["object_id"], bank, env)
        else:
            _, bank, env = cached
        variant = next(i for i, v in enumerate(bank.variants) if v.scale == trial["scale"])
        if trial["randomize_pose"]:
            reset_pose_only(env, trial["seed"], variant)
        else:
            env.reset(seed=trial["seed"], variant=variant, randomize=False)
        initial = dict(
            object_pose=env.data.qpos[env.index.object_qpos : env.index.object_qpos + 7].tolist(),
            goal=env.goal.tolist(),
            rest_height=env.rest_height,
            mass_multiplier=env.mass_multiplier,
            gain_multiplier=env.gain_multiplier,
            speed_multiplier=env.speed_multiplier,
            settling_steps=env.settling_steps,
        )
        action_finger_limits = np.asarray(env.index.finger_limits).tolist()
        assert env.evaluation and env.task["evaluation_seconds"] == 30.0
        assert env.task["hold_seconds"] == 2.0 and env.task["goal_tolerance"] == 0.1
        limits = torch.tensor(env.index.finger_limits, dtype=torch.float32)
        ah = torch.zeros((1, 1, 256))
        ch = torch.zeros_like(ah)
        observation = env.observations()
        original_goal = env.goal.copy()
        baseline_attempts = env.attempts

        def observe(e):
            nonlocal first_success, max_hold, max_lift
            max_hold = max(max_hold, e.hold_time)
            max_lift = max(max_lift, float(e.data.qpos[e.index.object_qpos + 2] - e.rest_height))
            if e.success and first_success is None:
                first_success = e.physics_steps * e.task["physics_dt"]

        with torch.inference_mode():
            for _ in range(math.ceil(30 / env.policy_dt)):
                actor_observation = torch.tensor(observation["teacher"])[None, None]
                critic_observation = torch.tensor(observation["critic"])[None, None]
                mean, _, ah, ch = policy(actor_observation, critic_observation, ah, ch)
                action = decode_action(mean[0, 0], limits)
                sent = action.numpy().copy()
                observation, reward, terminated, truncated, info = env.step(sent, observer=observe)
                assert np.array_equal(sent, action.numpy())
                assert np.array_equal(env.goal, original_goal)
                assert not np.any(env.data.xfrc_applied)
                assert not np.any(
                    env.data.qfrc_applied[env.index.object_dof : env.index.object_dof + 6]
                )
                position = env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3].copy()
                distance = float(np.linalg.norm(position - env.goal))
                closest = distance if closest is None else min(closest, distance)
                total_return += float(reward)
                max_wrist = max(max_wrist, float(info["wrist_limit_violation_rad"]))
                trace.append(
                    dict(
                        time=env.elapsed,
                        qpos=env.data.qpos.copy(),
                        qvel=env.data.qvel.copy(),
                        action=sent,
                        actor_observation=actor_observation[0, 0].numpy().copy(),
                        raw_policy_mean=mean[0, 0].numpy().copy(),
                        object=position,
                        engaged=env.engaged,
                        phase=info["phase"],
                        hold_time=env.hold_time,
                        success=env.success,
                    )
                )
                if env.success or terminated or truncated:
                    break
        if policy_digest(policy) != s["model_digest"]:
            raise AssertionError("Frozen policy parameters changed")
        assert all(p.grad is None and not p.requires_grad for p in policy.parameters())
        reason = (
            "success"
            if env.success
            else {0: "time_limit", 1: "fallen", 2: "unreachable"}[env.failure_reason]
        )
        result = dict(
            **base,
            status="valid",
            success=bool(env.success),
            end_reason=reason,
            simulated_seconds=env.elapsed,
            first_success_seconds=first_success,
            maximum_hold_seconds=max_hold,
            maximum_object_lift_m=max_lift,
            minimum_goal_distance_m=closest,
            episode_return=total_return,
            score_lift_switches=env.attempts - baseline_attempts,
            maximum_wrist_overrun_deg=float(np.rad2deg(max(0.0, max_wrist))),
            initial=initial,
            action_finger_limits=action_finger_limits,
            frozen_parameter_sha256=s["model_digest"],
        )
    except ResetNotSettledError as error:
        s["cache"] = None
        result = dict(
            **base, status="initialization_error", success=None, error=str(error), initial=initial
        )
    except (FloatingPointError, RuntimeError) as error:
        s["cache"] = None
        result = dict(
            **base, status="simulation_error", success=None, error=str(error), initial=initial
        )
    if trace:
        temporary = directory / "trajectory.tmp.npz"
        np.savez_compressed(
            temporary, **{k: np.asarray([row[k] for row in trace]) for k in trace[0]}
        )
        temporary.replace(directory / "trajectory.npz")
    result["wall_seconds"] = time.monotonic() - started
    atomic_json(directory / "result.json", result)
    return result


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def aggregate(protocol, trials, records):
    valid = [r for r in records if r["status"] == "valid"]
    summaries = []
    for oid in protocol["objects"]:
        for scale in protocol["scales"]:
            planned = sum(t["object_id"] == oid and t["scale"] == scale for t in trials)
            selected = [r for r in records if r["object_id"] == oid and r["scale"] == scale]
            usable = [r for r in selected if r["status"] == "valid"]
            successes = sum(r["success"] for r in usable)
            summaries.append(
                dict(
                    object_id=oid,
                    scale=scale,
                    planned=planned,
                    completed=len(selected),
                    valid=len(usable),
                    successes=successes,
                    errors=len(selected) - len(usable),
                    success_rate=successes / len(usable) if usable else None,
                    wilson_95=wilson(successes, len(usable)),
                )
            )
    sweeps = []
    for repeat in range(protocol["repeats"]):
        for scale in protocol["scales"]:
            selected = [
                r
                for r in records
                if r["repeat"] == repeat and r["scale"] == scale and r["status"] == "valid"
            ]
            sweeps.append(
                dict(
                    repeat=repeat,
                    scale=scale,
                    planned=len(protocol["objects"]),
                    valid=len(selected),
                    successes=sum(r["success"] for r in selected),
                    complete=len(selected) == len(protocol["objects"]),
                    object_fraction=sum(r["success"] for r in selected) / len(protocol["objects"])
                    if len(selected) == len(protocol["objects"])
                    else None,
                )
            )
    successes = sum(r["success"] for r in valid)
    complete_variant_rates = [r["success_rate"] for r in summaries]
    macro_rate = (
        float(np.mean(complete_variant_rates))
        if all(x is not None for x in complete_variant_rates)
        else None
    )
    return dict(
        planned=len(trials),
        completed=len(records),
        valid=len(valid),
        successes=successes,
        errors=len(records) - len(valid),
        window_success_rate=successes / len(valid) if valid else None,
        window_wilson_95=wilson(successes, len(valid)),
        equal_variant_macro_success_rate=macro_rate,
        ever_grasped_objects=len({r["object_id"] for r in valid if r["success"]}),
        total_objects=len(protocol["objects"]),
        ever_grasped_is_not_single_window_object_fraction=True,
        per_variant=summaries,
        single_window_sweeps=sweeps,
    )


def publish(root, protocol, trials, records, state, started):
    summary = aggregate(protocol, trials, records)
    summary.update(
        state=state,
        pid=os.getpid(),
        updated_local=time.strftime("%Y-%m-%d %H:%M:%S"),
        checkpoint_updates=protocol["checkpoint_progress"]["iterations"],
        wall_seconds=time.monotonic() - started,
        backend="CPU MuJoCo reference",
        protocol_sha256=protocol["identity_sha256"],
    )
    atomic_json(root / "status.json", summary)
    output = io.StringIO()
    fields = [
        "object_id",
        "scale",
        "planned",
        "completed",
        "valid",
        "successes",
        "errors",
        "success_rate",
    ]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(summary["per_variant"])
    tmp = root / "per_object_scale.tmp.csv"
    tmp.write_text(output.getvalue())
    tmp.replace(root / "per_object_scale.csv")
    return summary


def prepare(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "run_source").mkdir()
    shutil.copyfile(__file__, root / "run_source/evaluate_ycb_frozen.py")
    shutil.copyfile(args.checkpoint, root / "teacher.pt")
    shutil.copyfile(args.config, root / "configuration.toml")
    shutil.copyfile(args.prior, root / "position_prior.npz")
    checkpoint = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    if checkpoint["kind"] != "teacher":
        raise ValueError("Teacher checkpoint required")
    manifest_path = args.data_root.resolve() / "ycb/manifest.json"
    data = json.loads(manifest_path.read_text())
    objects = sorted(x["id"] for x in data["objects"] if x.get("mesh"))
    if args.objects:
        if not set(args.objects) <= set(objects):
            raise ValueError("Requested object absent from verified manifest")
        objects = sorted(args.objects)
    protocol = dict(
        schema=1,
        dataset="ycb",
        objects=objects,
        scales=args.scales,
        repeats=args.repeats,
        base_seed=args.seed,
        workers=args.workers,
        data_root=str(args.data_root.resolve()),
        dataset_manifest_sha256=digest(manifest_path),
        checkpoint_sha256=digest(root / "teacher.pt"),
        checkpoint_progress=checkpoint["progress"],
        source_commit=args.source_commit,
        source_sha256=digest(__file__),
        config_sha256=digest(root / "configuration.toml"),
        prior_sha256=digest(root / "position_prior.npz"),
        backend="CPU MuJoCo reference",
        policy_mode="deterministic online teacher",
        evaluation_seconds=30.0,
        continuous_hold_seconds=2.0,
        goal_tolerance_m=0.1,
        pose_randomization="original verified support face; yaw uniform +/-pi; "
        "xy uniform inside original +/-3cm spawn box",
        physical_randomization="nominal mass, gain, speed; fixed palm offset",
        arm_control="unchanged original",
        stop_after_first_success=True,
        paper_exact_object_list_and_sampling_unknown=True,
        per_attempt_metric="not claimed: author attempt segmentation unpublished",
        pilot=args.pilot,
    )
    trials = trials_for(objects, args.scales, args.repeats, args.seed)
    if args.pilot:
        for copy_index in range(2):
            trials.append(
                dict(
                    trial_id=f"control_sugar_{copy_index}",
                    object_id="004_sugar_box",
                    scale=1.0,
                    repeat=0,
                    seed=0,
                    randomize_pose=False,
                )
            )
    protocol["trials_sha256"] = json_digest(trials)
    if args.runtime_state:
        state = json.loads(args.runtime_state.read_text())
        protocol["runtime_root"] = state["workspace"]
        protocol["runtime_files_sha256"] = state["expected_source_hashes"]
    protocol["identity_sha256"] = json_digest(protocol)
    atomic_json(root / "protocol.json", protocol)
    atomic_json(root / "trials.json", trials)
    validate_protocol(root, protocol, trials)
    publish(root, protocol, trials, [], "prepared", time.monotonic())
    print(json.dumps(dict(output=str(root), objects=len(objects), planned=len(trials))))


def run(args):
    root = args.output.resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    validate_protocol(root, protocol, trials)
    records = []
    pending = []
    for trial in trials:
        path = root / "episodes" / trial["trial_id"] / "result.json"
        if path.exists():
            records.append(existing_result(path, trial, protocol))
        else:
            pending.append(trial)
    started = time.monotonic()
    publish(root, protocol, trials, records, "running", started)
    context = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=protocol["workers"],
        mp_context=context,
        initializer=initialize_worker,
        initargs=(str(root),),
    )
    futures = {}
    try:
        futures = {pool.submit(run_trial, trial): trial for trial in pending}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            records.append(result)
            summary = publish(root, protocol, trials, records, "running", started)
            print(
                json.dumps(
                    dict(
                        completed=summary["completed"],
                        planned=summary["planned"],
                        successes=summary["successes"],
                        errors=summary["errors"],
                        last_trial=result["trial_id"],
                        status=result["status"],
                    )
                ),
                flush=True,
            )
    except BaseException as error:
        for future in futures:
            future.cancel()
        summary = publish(root, protocol, trials, records, "failed", started)
        summary["fatal_error"] = f"{type(error).__name__}: {error}"
        atomic_json(root / "status.json", summary)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    summary = publish(
        root,
        protocol,
        trials,
        records,
        "complete" if len(records) == len(trials) else "incomplete",
        started,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("per_variant", "single_window_sweeps")}
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("prepare", "run"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--objects", nargs="+")
    p.add_argument("--scales", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--source-commit", default="uncommitted diagnostic")
    p.add_argument("--runtime-state", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.kind == "prepare":
        if not all((args.checkpoint, args.config, args.prior, args.data_root)):
            p.error("prepare requires checkpoint, config, prior and data-root")
        if args.repeats < 1 or args.workers < 1 or any(x <= 0 for x in args.scales):
            p.error("Positive repeat/worker counts and scales required")
        if len(set(args.scales)) != len(args.scales):
            p.error("Duplicate scales would overwrite trial identifiers")
        if args.objects and len(set(args.objects)) != len(args.objects):
            p.error("Duplicate objects would corrupt balanced quotas")
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
