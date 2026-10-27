"""Measure hand/object proxy distances in actual saved training clips.

Only reconstructs recorded kinematics, without dynamics. Older video arrays
lack the initial object estimate and arm target, so those cannot be recovered
exactly from the picture. Early activation and late motion are kept distinct.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.visualization import set_recorded_object_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((run / "configuration.json").read_text())
    clips = []
    used = set()
    for path in sorted((run / "monitor/clips").glob("*/motion.npz")):
        manifest = json.loads((path.parent / "clip.json").read_text())
        with np.load(path) as stored:
            motion = {key: stored[key].copy() for key in stored.files}
            for value in np.unique(motion["variant_index"]):
                row = manifest["variants"][int(value)]
                used.add(row["object_id"])
        clips.append((path, manifest, motion))
    protocol = json.loads((run / "protocol.json").read_text())
    bank = ObjectBank(protocol["data_root"], config, object_ids=sorted(used))
    model, index = bank.model, bank.index
    data = mujoco.MjData(model)
    mapped = {(v.object_id, v.scale): v for v in bank.variants}
    hand = [
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in index.contact_bodies and model.geom_contype[g]
    ]
    rows = []
    for path, manifest, motion in clips:
        stats = []
        for slot, world in enumerate(manifest["worlds"]):
            vi = motion["variant_index"][:, slot]
            boundaries = np.r_[
                0,
                np.flatnonzero((vi[1:] != vi[:-1]) | (np.diff(motion["elapsed"][:, slot]) < -0.01))
                + 1,
                len(vi),
            ]
            for first, last in zip(boundaries[:-1], boundaries[1:]):
                v = int(vi[first])
                meta = manifest["variants"][v]
                variant = mapped[meta["object_id"], meta["scale"]]
                set_recorded_object_geometry(model, bank.object_geoms, variant)
                objects = [
                    g
                    for g in range(model.ngeom)
                    if int(model.geom_bodyid[g]) == index.object_body and model.geom_contype[g]
                ]
                segment = []
                for frame in range(first, last):
                    data.qpos[:] = motion["qpos"][frame, slot]
                    data.qvel[:] = motion["qvel"][frame, slot]
                    mujoco.mj_kinematics(model, data)
                    palm = data.site_xpos[index.palm_site].copy()
                    position = data.xpos[index.object_body].copy()
                    distance = 0.75
                    for a in hand:
                        for b in objects:
                            d = mujoco.mj_geomDistance(model, data, a, b, 0.75, None)
                            if d < distance:
                                distance = d
                    segment.append(
                        [
                            float(motion["time"][frame]),
                            float(motion["elapsed"][frame, slot]),
                            *palm,
                            *position,
                            float(np.linalg.norm(palm - position)),
                            distance,
                            int(motion["engaged"][frame, slot]),
                            int(motion["phase"][frame, slot]),
                        ]
                    )
                values = np.array(segment)
                engaged = np.flatnonzero(values[:, -2] > 0)
                summary = {
                    "clip": path.parent.name,
                    "slot": slot,
                    "world": world,
                    **meta,
                    "first_frame": int(first),
                    "last_frame": int(last - 1),
                    "elapsed_range": values[[0, -1], 1].tolist(),
                    "object_start": values[0, 5:8].tolist(),
                    "object_end": values[-1, 5:8].tolist(),
                    "object_displacement_mm": float(
                        np.linalg.norm(values[-1, 5:8] - values[0, 5:8]) * 1000
                    ),
                    "palm_object_min_mm": float(values[:, 8].min() * 1000),
                    "surface_gap_min_mm": float(values[:, 9].min() * 1000),
                    "surface_gap_start_mm": float(values[0, 9] * 1000),
                    "surface_gap_end_mm": float(values[-1, 9] * 1000),
                    "engaged_frames": len(engaged),
                    "lift_frames": int((values[:, -1] > 0).sum()),
                    "first_engaged_surface_gap_mm": float(values[engaged[0], 9] * 1000)
                    if len(engaged)
                    else None,
                    "first_engaged_palm_distance_mm": float(values[engaged[0], 8] * 1000)
                    if len(engaged)
                    else None,
                }
                summary["engagement_transition_observed"] = bool(
                    values[0, -2] == 0 and len(engaged)
                )
                if all(key in motion for key in ("active_goal", "object_estimate")):
                    q = motion["active_goal"][first:last, slot]
                    est = motion["object_estimate"][first:last, slot]
                    summary["active_goal_error_min_mm"] = float(
                        np.linalg.norm(values[:, 2:5] - q, axis=1).min() * 1000
                    )
                    summary["object_estimate_error_max_mm"] = float(
                        np.linalg.norm(values[:, 5:8] - est, axis=1).max() * 1000
                    )
                stats.append(summary)
                rows.append(summary)
                np.save(out / f"{path.parent.name}_slot{slot}_frame{first}.npy", values)
        print(json.dumps({"clip": path.parent.name, "segments": len(stats)}), flush=True)
    (out / "report.json").write_text(
        json.dumps(
            {
                "columns": [
                    "clip_time",
                    "elapsed",
                    "palm_x",
                    "palm_y",
                    "palm_z",
                    "object_x",
                    "object_y",
                    "object_z",
                    "palm_object_distance",
                    "collision_surface_gap",
                    "engaged",
                    "lift",
                ],
                "rows": rows,
                "limitation": ("Distances use actual convex collision pieces. "
                           "Older video arrays do not retain the target/initial estimate."),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
