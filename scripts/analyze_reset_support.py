"""Separate recorded reset motion, support gaps and sampled CPU discrepancies.

Descriptive displacement bins do not replace the task's unchanged reset guard.
CPU probes use the same pre-step object state and inertial parameters in an
isolated original finite-table scene. This is not full-robot state replay.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from compare_object_rest_backends import standalone

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank


def pose_excursion(states):
    positions = states[:, :3]
    quats = states[:, 3:7].astype(np.float64)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    cosine = np.clip(np.abs(quats @ quats[0]), 0, 1)
    return {
        "position_excursion_mm": float(np.linalg.norm(positions - positions[0], axis=-1).max()
                                       * 1000),
        "net_drift_mm": float(np.linalg.norm(positions[-1] - positions[0]) * 1000),
        "rotation_excursion_deg": float(np.rad2deg(2 * np.arccos(cosine)).max()),
    }


def cpu_scene(bank, variant, multiplier, mesh):
    model = standalone(bank, variant, multiplier, mesh)
    for target_name, original_id in (
        ("table", bank.model.geom("table").id),
        ("object_geom", bank.object_geoms[0]),
    ):
        target_id = model.geom(target_name).id
        for field in ("geom_friction", "geom_condim", "geom_solref", "geom_solimp",
                      "geom_solmix", "geom_priority", "geom_margin", "geom_gap"):
            getattr(model, field)[target_id] = getattr(bank.model, field)[original_id]
    return model


def cpu_probe(bank, variant, multiplier, mesh, trace, world, gap_frames, dt, output,
              from_reset=False):
    model = cpu_scene(bank, variant, multiplier, mesh)
    data = mujoco.MjData(model)
    probes = []
    if len(gap_frames):
        selected = gap_frames[np.unique(np.linspace(0, len(gap_frames) - 1,
                                                    min(5, len(gap_frames))).astype(int))]
    else:
        selected = np.array([], dtype=int)
    for frame in selected:
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:] = trace[frame, world, :7], trace[frame, world, 7:]
        mujoco.mj_forward(model, data)
        probes.append({
            "pre_step_frame": int(frame), "time_seconds": float(frame * dt),
            "cpu_contact_count": int(data.ncon),
            "cpu_active_contact_count": sum(contact.dist <= 0 for contact in data.contact),
            "cpu_contact_min_distance_m": float(min(c.dist for c in data.contact))
            if data.ncon else None,
            "cpu_constraint_force": data.qfrc_constraint.tolist(),
            "warp_counted_table_contacts": 0,
        })
    start = max(0, len(trace) - round(1 / dt) - 1)
    count = len(trace) - start - 1
    initial = np.array(trace[start, world], dtype=np.float64)
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = initial[:7], initial[7:]
    cpu = np.empty((count + 1, 13))
    cpu[0] = initial
    contacts = np.empty(count, dtype=int)
    forces = np.empty((count, 6))
    for step in range(count):
        mujoco.mj_step(model, data)
        cpu[step + 1] = np.r_[data.qpos, data.qvel]
        contacts[step], forces[step] = data.ncon, data.qfrc_constraint
    arrays = dict(cpu=cpu, warp=np.asarray(trace[start:, world]),
                  cpu_contact_count=contacts, cpu_constraint_force=forces)
    reset_summary = {}
    if from_reset:
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:] = trace[0, world, :7], trace[0, world, 7:]
        reset_states = np.empty((len(trace), 13))
        reset_states[0] = trace[0, world]
        reset_contacts = np.empty(len(trace) - 1, dtype=int)
        for step in range(len(trace) - 1):
            mujoco.mj_step(model, data)
            reset_states[step + 1] = np.r_[data.qpos, data.qvel]
            reset_contacts[step] = data.ncon
        arrays.update(cpu_from_reset=reset_states, cpu_from_reset_contacts=reset_contacts)
        reset_summary = {
            "cpu_from_reset_last_second": pose_excursion(reset_states[start:]),
            "cpu_from_reset_full_trajectory": pose_excursion(reset_states),
            "cpu_from_reset_last_second_without_contacts": int((reset_contacts[start:] == 0).sum()),
        }
    np.savez_compressed(output, **arrays)
    return {
        **reset_summary,
        "world": world, "object_id": variant.object_id, "scale": variant.scale,
        "mass_multiplier": multiplier, "mass_kg": float(model.body_mass[1]),
        "inertia_kg_m2": model.body_inertia[1].tolist(),
        "cpu_continuation": pose_excursion(cpu),
        "warp_continuation": pose_excursion(np.asarray(trace[start:, world])),
        "cpu_steps_without_contacts": int((contacts == 0).sum()),
        "frozen_gap_probes": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cpu-worlds", type=int, default=12)
    parser.add_argument("--cpu-from-reset", action="store_true")
    parser.add_argument("--probe-zero-forces", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.run / "report.json").read_text())
    config = json.loads((args.run / "configuration.json").read_text())
    dt = source["physics_dt"]
    trace = np.load(args.run / "object_motion_1ms.npy", mmap_mode="r")
    force = np.load(args.run / "object_generalized_constraint.npy", mmap_mode="r")
    contacts = np.load(args.run / "contact_counts_1ms.npy", mmap_mode="r")
    steps = min(len(force), round(1 / dt))
    start = len(force) - steps
    tail_force = np.asarray(force[start:])
    tail_contacts = np.asarray(contacts[start:])
    tail_motion = np.asarray(trace[start + 1:])
    missing = tail_contacts[..., 0] == 0
    all_missing = np.asarray(contacts[..., 0]) == 0
    zero_force = (tail_force == 0).all(-1)
    linear = np.linalg.norm(tail_motion[..., 7:10], axis=-1)
    angular = np.linalg.norm(tail_motion[..., 10:13], axis=-1)
    rows = []
    for original in source["per_world"]:
        world = original["world"]
        rows.append(original | {
            "last_second_steps_without_table_contact": int(missing[:, world].sum()),
            "last_second_zero_constraint_steps": int(zero_force[:, world].sum()),
            "last_second_no_table_and_zero_constraint_steps": int(
                (missing[:, world] & zero_force[:, world]).sum()),
            "last_second_robot_contact_steps": int((tail_contacts[:, world, 1] > 0).sum()),
            "last_second_mean_constraint_force_z_N": float(tail_force[:, world, 2].mean()),
            "last_second_min_constraint_force_z_N": float(tail_force[:, world, 2].min()),
            "last_second_max_constraint_force_z_N": float(tail_force[:, world, 2].max()),
            "last_second_max_linear_mm_s": float(linear[:, world].max() * 1000),
            "last_second_max_angular_rad_s": float(angular[:, world].max()),
            "last_second_linear_exceed_steps": int(
                (linear[:, world] > config["task"]["settle_linear_speed"]).sum()),
            "last_second_angular_exceed_steps": int(
                (angular[:, world] > config["task"]["settle_angular_speed"]).sum()),
        })
    failed = [row for row in rows if row["strict_gate_failed"]]
    descriptive = [{
        "position_mm": threshold, "rotation_deg": threshold,
        "failed_within_both": sum(row["max_position_excursion_m"] * 1000 <= threshold
                                  and row["max_rotation_excursion_deg"] <= threshold
                                  for row in failed),
        "all_within_both": sum(row["max_position_excursion_m"] * 1000 <= threshold
                               and row["max_rotation_excursion_deg"] <= threshold for row in rows),
    } for threshold in (0.1, 0.5, 1, 2, 5)]
    report = {
        "scope": __doc__, "source_run": str(args.run),
        "warp_collision_kernel": source.get("warp_collision_kernel", "legacy"),
        "worlds": source["worlds"], "strict_gate_failed": len(failed),
        "descriptive_bins_not_acceptance": descriptive,
        "failed_with_any_last_second_table_gap": sum(
            row["last_second_steps_without_table_contact"] > 0 for row in failed),
        "all_with_any_last_second_table_gap": sum(
            row["last_second_steps_without_table_contact"] > 0 for row in rows),
        "full_trajectory_gap_worlds": int(all_missing.any(0).sum()),
        "full_trajectory_gap_steps": int(all_missing.sum()),
        "full_trajectory_gap_steps_by_second": [
            int(all_missing[i:i + round(1 / dt)].sum())
            for i in range(0, len(all_missing), round(1 / dt))
        ],
        "failed_over_5mm_last_second": sum(row["max_position_excursion_m"] > 0.005
                                          for row in failed),
        "robot_contact_worlds": source["worlds_with_sampled_robot_object_contact"],
        "initial_applied_force_max_abs": source.get("initial_applied_force_max_abs"),
        "source_report_sha256": sha256(args.run / "report.json"),
        "script_sha256": sha256(__file__), "per_world": rows, "cpu_probes": [],
        "last_second_zero_constraint_worlds": int(zero_force.any(0).sum()),
        "last_second_zero_constraint_steps": int(zero_force.sum()),
        "zero_constraint_frozen_probes": [],
    }
    selected = []
    gap_totals = all_missing.sum(0)
    gap_rows = sorted(rows, key=lambda row: gap_totals[row["world"]], reverse=True)
    for row in gap_rows:
        if gap_totals[row["world"]] > 0:
            selected.append(row["world"])
        if len(selected) >= min(4, args.cpu_worlds):
            break
    objects = set()
    for row in sorted(failed, key=lambda row: row["max_position_excursion_m"], reverse=True):
        if row["object_id"] in objects or row["world"] in selected:
            continue
        selected.append(row["world"])
        objects.add(row["object_id"])
        if len(selected) >= max(1, args.cpu_worlds - 3):
            break
    small = sorted((row for row in failed if row["max_position_excursion_m"] <= 0.0001
                    and row["max_rotation_excursion_deg"] <= 0.1),
                   key=lambda row: row["last_second_max_angular_rad_s"], reverse=True)
    for row in small:
        if row["world"] not in selected:
            selected.append(row["world"])
        if len(selected) >= args.cpu_worlds:
            break
    selected = selected[:args.cpu_worlds] if args.cpu_worlds > 0 else []
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("per_world", "cpu_probes", "scope")}), flush=True)
    if selected or args.probe_zero_forces:
        print("Building unchanged object bank for isolated CPU comparisons", flush=True)
        bank = ObjectBank(args.data_root, config)
        initial = np.load(args.run / "initial_world_state.npz")
        choices = np.load(args.run / "variant_index.npy")
        manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
        paths = {row["id"]: args.data_root / "ycb" / row["mesh"]
                 for row in manifest["objects"] if row.get("mesh")}
        for world in selected:
            variant = bank.variants[int(choices[world])]
            frames = np.flatnonzero(all_missing[:, world])
            result = cpu_probe(bank, variant, float(initial["mass_multiplier"][world]),
                               paths[variant.object_id], trace, world, frames, dt,
                               args.output / f"world_{world}_cpu_comparison.npz",
                               from_reset=args.cpu_from_reset)
            report["cpu_probes"].append(result)
            print(json.dumps(result), flush=True)
        if args.probe_zero_forces:
            for world in np.flatnonzero(zero_force.any(0)):
                variant = bank.variants[int(choices[world])]
                model = cpu_scene(bank, variant, float(initial["mass_multiplier"][world]),
                                  paths[variant.object_id])
                data = mujoco.MjData(model)
                for frame in np.flatnonzero(zero_force[:, world]) + start:
                    mujoco.mj_resetData(model, data)
                    data.qpos[:], data.qvel[:] = trace[frame, world, :7], trace[frame, world, 7:]
                    mujoco.mj_forward(model, data)
                    report["zero_constraint_frozen_probes"].append({
                        "world": int(world), "object_id": variant.object_id,
                        "pre_step_frame": int(frame),
                        "warp_table_contact_count": int(contacts[frame, world, 0]),
                        "cpu_contact_count": int(data.ncon),
                        "cpu_constraint_force": data.qfrc_constraint.tolist(),
                    })
            print("Completed zero-constraint frozen probes", flush=True)
    report["sampled_cpu_gap_states_with_contact"] = sum(
        row["cpu_active_contact_count"] > 0 for case in report["cpu_probes"]
        for row in case["frozen_gap_probes"])
    report["sampled_cpu_gap_states"] = sum(len(case["frozen_gap_probes"])
                                            for case in report["cpu_probes"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
