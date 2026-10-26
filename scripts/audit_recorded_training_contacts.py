"""Measure persistent coupling errors and contact geometry in recorded training.

No physics is stepped. CPU contacts are recomputed at measured Warp poses and
must not be described as the original GPU contacts, support forces or rewards.
Thresholds below are descriptive bins, not new training acceptance criteria.
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import MIMIC_JOINTS
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.visualization import set_recorded_object_geometry


def durations(mask, dt):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return {"total_s": float(mask.sum() * dt),
            "longest_continuous_s": float(lengths.max(initial=0) * dt),
            "fraction": float(mask.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-stride", type=int, default=1)
    args = parser.parse_args()
    if args.contact_stride < 1:
        parser.error("Positive stride required")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    capture = json.loads((args.capture / "demo_capture.json").read_text())
    selected = capture["selected_worlds"]
    bank = ObjectBank(protocol["data_root"], config,
                      object_ids=[row["object_id"] for row in selected], scales=[1.0])
    model, index = bank.model, bank.index
    data = mujoco.MjData(model)
    hands, obj = set(index.contact_bodies), index.object_body
    table = model.geom("table").id
    pairs = [(int(model.joint(child).qposadr[0]), int(model.joint(parent).qposadr[0]))
             for child, parent in MIMIC_JOINTS]
    categories = ["object_table", "hand_table", "hand_object", "hand_self"]
    report = {"scope": __doc__, "source_capture": str(args.capture),
              "contact_stride_ms": args.contact_stride * config["task"]["physics_dt"] * 1000,
              "results": [],
              "reward_rule_source": (
                  "device_contacts.contact_links: inner coverage requires object body"),
              "reward_limitations": [
                  "This geometry audit does not reconstruct GPU coverage/reward; see any "
                  "separately saved reward_contact_boundaries.npz for that evidence.",
                  "CPU contacts below are geometry checks, not exact original GPU reward replay.",
                  "No penetration-depth cutoff is applied by the current coverage rule; "
                  "CAD and normal filters apply.",
              ], "script_sha256": sha256(Path(__file__))}
    for selected_world in selected:
        variant = next(v for v in bank.variants if v.object_id == selected_world["object_id"])
        set_recorded_object_geometry(model, bank.object_geoms, variant)
        path = args.capture / f"world_{selected_world['world']}_motion.npz"
        saved = np.load(path)
        qpos = saved["qpos"]
        times = saved["time"]
        dt = config["task"]["physics_dt"]
        mimic = np.max(np.stack([abs(qpos[:, child] - qpos[:, parent])
                                for child, parent in pairs]), axis=0)
        finger_speed = np.abs(saved["qvel"][:, index.finger_dofs]).max(axis=1)
        frames = np.arange(0, len(qpos), args.contact_stride)
        minimum = np.full((len(frames), len(categories)), np.nan)
        counts = np.zeros_like(minimum, dtype=int)
        worst_geoms = [None for _ in categories]
        worst_distances = np.zeros(len(categories))
        for target, frame in enumerate(frames):
            data.qpos[:] = qpos[frame]
            mujoco.mj_fwdPosition(model, data)
            for contact in data.contact:
                if contact.dist > 0:
                    continue
                ga, gb = map(int, contact.geom)
                a, b = map(int, model.geom_bodyid[[ga, gb]])
                category = None
                if table in (ga, gb) and obj in (a, b):
                    category = 0
                elif table in (ga, gb) and (a in hands or b in hands):
                    category = 1
                elif (a == obj and b in hands) or (b == obj and a in hands):
                    category = 2
                elif a in hands and b in hands:
                    category = 3
                if category is None:
                    continue
                distance = float(contact.dist)
                if counts[target, category] == 0 or distance < minimum[target, category]:
                    minimum[target, category] = distance
                counts[target, category] += 1
                if distance < worst_distances[category]:
                    worst_distances[category] = distance
                    worst_geoms[category] = [model.geom(ga).name, model.geom(gb).name]
        row = {**selected_world,
               "mimic_error_max_rad": float(mimic.max()),
               "mimic_error_max_deg": float(np.rad2deg(mimic.max())),
               "mimic_descriptive_bins_rad": {
                   str(threshold): durations(mimic > threshold, dt)
                   for threshold in (.01, .05, .1)},
               "finger_speed_descriptive_bins_rad_s": {
                   str(threshold): durations(finger_speed > threshold, dt)
                   for threshold in (5., 10., 20.)},
               "CPU_geometry_contacts": {}}
        for category, name in enumerate(categories):
            present = counts[:, category] > 0
            depth = np.maximum(-np.nan_to_num(minimum[:, category]), 0)
            worst = int(depth.argmax())
            row["CPU_geometry_contacts"][name] = {
                "sampled_contact_seconds": float(present.sum() * dt * args.contact_stride),
                "maximum_depth_mm": float(depth[worst] * 1000),
                "maximum_depth_time_s": float(times[frames[worst]]) if present.any() else None,
                "maximum_depth_geom_pair": worst_geoms[category],
                "depth_over_1mm": durations(depth > .001, dt * args.contact_stride),
                "depth_over_2mm": durations(depth > .002, dt * args.contact_stride),
                "depth_over_5mm": durations(depth > .005, dt * args.contact_stride),
            }
        np.savez_compressed(args.output / f"world_{selected_world['world']}_audit.npz",
                            time=times, mimic=mimic, finger_speed=finger_speed,
                            contact_time=times[frames], CPU_contact_distance=minimum,
                            CPU_contact_count=counts)
        report["results"].append(row)
        print(json.dumps(row), flush=True)
    report["wall_seconds"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
