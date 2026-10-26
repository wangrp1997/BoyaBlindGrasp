"""Audit nominal stable poses and ideal fixed palm targets, without dynamics.

Rigidly translate the open hand from HOME to its desired palm location. This
does not solve arm IK or prove grasp impossibility; it measures actual CAD
table clearance and dimensions for every retained object/scale.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, HOME, MIMIC_JOINTS
from boya_blind_grasp.task import ObjectBank, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    bank = ObjectBank(args.data_root, config)
    model, index = bank.model, bank.index
    data = mujoco.MjData(model)
    data.qpos[index.palm_qpos] = HOME
    data.qpos[index.finger_qpos] = [config["pregrasp"][name] for name in FINGER_JOINTS]
    for child, parent in MIMIC_JOINTS:
        data.qpos[model.joint(child).qposadr] = data.qpos[model.joint(parent).qposadr]
    mujoco.mj_kinematics(model, data)
    palm = data.site_xpos[index.palm_site].copy()
    palm_rotation = data.site_xmat[index.palm_site].reshape(3, 3).copy()
    table = model.geom("table").id
    top = float(model.geom_pos[table, 2] + model.geom_size[table, 2])
    hand = {}
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if body not in index.contact_bodies or not model.geom_contype[geom]:
            continue
        mesh = int(model.geom_dataid[geom])
        if mesh < 0:
            continue
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = (model.mesh_vert[start:start + count]
                    @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        hand[model.body(body).name] = np.asarray(vertices, dtype=float)
    hand_vertices = np.concatenate(list(hand.values()))
    distal = np.concatenate([v for name, v in hand.items() if name.endswith("distal")])
    rows = []
    for number, variant in enumerate(bank.variants):
        quat = bank.support_quaternions[number]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        support = bank.proxies.support_vertices[number] if bank.proxies else variant.vertices
        position = np.r_[config["task"]["spawn_xy"], top - (support @ rotation.T)[:, 2].min()]
        target = position - palm_rotation @ np.asarray(config["task"]["object_in_palm"])
        shift = target - palm
        original_world = variant.vertices @ rotation.T + position
        clearances = {name: float((vertices[:, 2] + shift[2] - top).min())
                      for name, vertices in hand.items()}
        semantic_container = (variant.object_id in ("024_bowl", "025_mug", "029_plate")
                              or variant.object_id.startswith("065-"))
        # +Z is an explicit source-frame annotation for these named YCB vessels only.
        source_up_world_z = float(rotation[2, 2]) if semantic_container else None
        rows.append({
            "object_id": variant.object_id, "scale": variant.scale,
            "source_sha256": variant.source_sha256, "support_quaternion": quat.tolist(),
            "annotated_source_up_world_z": source_up_world_z,
            "container_inverted_by_source_axis": (
                source_up_world_z < -.9 if source_up_world_z is not None else None),
            "original_CAD_world_extents_mm": (np.ptp(original_world, axis=0) * 1000).tolist(),
            "nominal_object_position": position.tolist(), "nominal_palm_target": target.tolist(),
            "open_hand_table_clearance_mm": min(clearances.values()) * 1000,
            "palm_table_clearance_mm": clearances["palm"] * 1000,
            "per_link_table_clearance_mm": {k: v * 1000 for k, v in clearances.items()},
            "open_distal_xy_extents_mm": (np.ptp(distal[:, :2], axis=0) * 1000).tolist(),
        })
    report = {"scope": __doc__, "rows": rows, "variants": len(rows),
              "all_object_ids_retained": True,
              "open_hand_CAD_extents_mm": (np.ptp(hand_vertices, axis=0) * 1000).tolist(),
              "script_sha256": sha256(Path(__file__)),
              "limitations": [
                  "Nominal yaw/offset only; production random yaw changes relative access.",
                  "No arm IK, force closure or dynamics: not a grasp-feasibility certificate.",
                  "Large whole-object extent does not rule out a local edge or handle grasp.",
                  "Finger motion cannot resolve palm-table overlap at a fixed palm pose.",
                  "Source +Z semantic labels are manual, not published author reset data.",
              ]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"variants": len(rows),
                      "palm_target_below_table": sum(
                          r["palm_table_clearance_mm"] < 0 for r in rows),
                      "open_finger_target_below_table": sum(
                          r["open_hand_table_clearance_mm"] < 0 for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
