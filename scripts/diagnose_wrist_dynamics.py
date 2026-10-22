"""Capture a wrist fault and branch parameter comparisons from one full state."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from run_prior_pilot import OBJECTS

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, enable_wrist_trace
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.robot import WRIST_JOINTS
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def summarize(env, trace, error):
    values = trace.values.cpu().numpy()
    bounds = env.palm_limits[-2:].cpu().numpy()
    angles = values[..., trace.names.index("q_after")]
    overrun = np.maximum(bounds[:, 0] - angles, angles - bounds[:, 1])
    step, world, axis = np.unravel_index(np.argmax(overrun), overrun.shape)
    sample = {name: float(values[step, world, axis, i]) for i, name in enumerate(trace.names)}
    return {
        "maximum_overrun_deg": float(np.rad2deg(max(0, overrun.max()))),
        "world": int(world),
        "joint": WRIST_JOINTS[axis],
        "substep": int(step),
        "peak_sample": sample,
        "failure": error,
        "command_min_deg": np.rad2deg(
            values[..., trace.names.index("command")].min(axis=(0, 1))
        ).tolist(),
        "command_max_deg": np.rad2deg(
            values[..., trace.names.index("command")].max(axis=(0, 1))
        ).tolist(),
        "maximum_absolute_velocity_rad_s": float(
            np.max(np.abs(values[..., trace.names.index("velocity_after")]))
        ),
    }, values


def environment_from_snapshot(snapshot):
    """Reconstruct recorded numerical stops for explicit diagnostics only.

    Ordinary training keeps its constraint-version check. Immutable robot/object
    metadata must match before using the older model recorded in this snapshot.
    """
    expected = snapshot.metadata["assets"]
    objects = list(dict.fromkeys(v["id"] for v in expected["objects"]))
    scales = list(dict.fromkeys(v["scale"] for v in expected["objects"]))
    bank = ObjectBank(
        Path("datasets"),
        copy.deepcopy(snapshot.metadata["configuration"]),
        object_ids=objects,
        scales=scales,
    )

    def immutable(metadata):
        return {k: v for k, v in metadata.items() if k not in ("wrist_constraints", "fingerprint")}

    if immutable(bank.metadata) != immutable(expected):
        raise ValueError("Recorded robot/object assets differ; cannot reconstruct snapshot")
    for name in ("jnt_solref", "jnt_solimp", "jnt_margin", "dof_damping"):
        getattr(bank.model, name)[:] = snapshot.values[f"model_static.{name}"][0].cpu().numpy()
    bank.metadata = copy.deepcopy(expected)
    return WarpTask(
        bank,
        worlds=snapshot.metadata["worlds"],
        evaluation=snapshot.metadata.get("evaluation", False),
    )


def capture_historical(failure):
    previous = json.loads((failure / "failure.json").read_text())
    source = np.load(failure / "failure_states.npz", allow_pickle=False)
    config = previous.get("configuration", load_config())
    bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[1.0])
    env = WarpTask(bank, worlds=source["actions"].shape[1], seed=previous["seed"])
    env.reset()
    env.step(decode_action(torch.zeros((env.worlds, 17), device=env.device), env.finger_limits))
    env.reset()
    initial_difference = float(np.max(np.abs(env.qpos.cpu().numpy() - source["initial_qpos"])))
    fault, failing_action, boundary, largest = None, None, None, -1.0
    for i, action in enumerate(source["actions"]):
        before = TaskSnapshot.capture(env)
        reason = None
        try:
            env.step(torch.tensor(action, device=env.device))
        except FloatingPointError as exc:
            reason = str(exc)
        maximum = float(torch.rad2deg(env.wrist_violation.max()))
        if maximum > largest:
            fault, failing_action, boundary, largest = before, action.copy(), i, maximum
        if i % 8 == 0 or reason:
            print(
                json.dumps(
                    {"policy_step": i + 1, "maximum_overrun_deg": maximum, "failure": reason}
                ),
                flush=True,
            )
        if reason:
            break
    else:
        raise RuntimeError(
            "Current model did not reproduce a wrist fault; use --snapshot to replay the "
            "recorded older numerical model"
        )
    return env, fault, failing_action, boundary, largest, initial_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--failure", type=Path, default=Path("runs/prior_pilot_2026-10-22/no_prior_seed0")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Frozen snapshot with sibling action.npy")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory to preserve prior evidence")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.snapshot:
        fault = TaskSnapshot.load(args.snapshot, "cuda:0")
        env = environment_from_snapshot(fault)
        failing_action = np.load(args.snapshot.parent / "action.npy", allow_pickle=False)
        recorded = json.loads((args.snapshot.parent / "report.json").read_text())
        boundary = recorded["source_policy_step"] - 1
        largest = recorded["new_capture_overrun_deg"]
        initial_difference = None
        source_actions_sha256 = recorded["source_actions_sha256"]
    else:
        env, fault, failing_action, boundary, largest, initial_difference = capture_historical(
            args.failure
        )
        source_actions_sha256 = sha256(args.failure / "failure_states.npz")
    bank = env.bank
    fault.save(args.output / "before_fault.npz")
    np.save(args.output / "action.npy", failing_action, allow_pickle=False)
    fault.restore(env)
    trace = enable_wrist_trace(env)
    joints = [env.reference.model.joint(name).id for name in WRIST_JOINTS]
    dofs = [env.reference.model.joint(name).dofadr[0] for name in WRIST_JOINTS]
    cases = {
        "baseline_4ms_a": {"timeconstant": 0.004},
        "baseline_4ms_b": {"timeconstant": 0.004},
        "stop_2ms": {"timeconstant": 0.002},
        "damping_0p1": {"timeconstant": 0.004, "damping": 0.1},
    }
    results, states, traces = {}, {}, {}
    for name, setting in cases.items():
        fault.restore(env)
        wp.to_torch(env.physics.model.jnt_solref)[:, joints, 0] = setting["timeconstant"]
        if "damping" in setting:
            wp.to_torch(env.physics.model.dof_damping)[:, dofs] = setting["damping"]
        reason = None
        try:
            env.step(torch.tensor(failing_action, device=env.device))
        except FloatingPointError as exc:
            reason = str(exc)
        results[name], traces[name] = summarize(env, trace, reason)
        results[name]["settings"] = setting
        states[name] = env.qpos.cpu().numpy().copy()
        np.savez_compressed(
            args.output / f"{name}.npz",
            trace=traces[name],
            qpos=states[name],
            qvel=env.qvel.cpu().numpy(),
            names=np.array(trace.names),
        )
        print(name, json.dumps(results[name]), flush=True)
    report = {
        "kind": "same-full-state wrist dynamics comparison",
        "source_failure": str(args.failure),
        "source_snapshot": str(args.snapshot) if args.snapshot else None,
        "source_actions_sha256": source_actions_sha256,
        "script_sha256": sha256(Path(__file__)),
        "snapshot_sha256": sha256(args.output / "before_fault.npz"),
        "worlds": env.worlds,
        "source_policy_step": boundary + 1,
        "new_capture_overrun_deg": largest,
        "initial_qpos_difference_from_historical_run": initial_difference,
        "historical_trajectory_is_not_exactly_reproduced": True,
        "all_branches_restore_same_full_snapshot": True,
        "baseline_repeat_qpos_max_difference": float(
            np.max(np.abs(states["baseline_4ms_a"] - states["baseline_4ms_b"]))
        ),
        "physics_dt": env.task["physics_dt"],
        "policy_steps": env.task["policy_steps"],
        "hardware_ranges_changed": False,
        "qpos_clipped_during_step": False,
        "wrist_constraints_at_capture": bank.metadata["wrist_constraints"],
        "snapshot_fields": len(fault.values),
        "snapshot_bytes": sum(v.numel() * v.element_size() for v in fault.values.values()),
        "results": results,
    }
    difference = np.abs(traces["baseline_4ms_a"] - traces["baseline_4ms_b"])
    fault_world = results["baseline_4ms_a"]["world"]
    report["baseline_repeat_by_field"] = {
        name: {
            "all_worlds_max_abs_difference": float(difference[..., i].max()),
            "fault_world_max_abs_difference": float(difference[:, fault_world, :, i].max()),
        }
        for i, name in enumerate(trace.names)
    }
    report["replay_scope"] = (
        "Identical restored allocated state and RNG; GPU contact computation is not bitwise "
        "deterministic. Report both repeated baseline trajectories and fault-world errors."
    )
    report["source_sha256"] = {
        str(path): sha256(path)
        for path in (
            Path("src/boya_blind_grasp/robot.py"),
            Path("src/boya_blind_grasp/warp_task.py"),
            Path("src/boya_blind_grasp/diagnostics.py"),
            Path(__file__).relative_to(Path.cwd()),
        )
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
