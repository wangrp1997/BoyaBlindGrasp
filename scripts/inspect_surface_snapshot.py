"""Check the saved deepest GPU contacts against CPU hulls and both original CADs."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import MIMIC_JOINTS
from boya_blind_grasp.surfaces import nearest_triangle
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.visualization import set_recorded_object_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    event = json.loads((args.capture / "surface_peak_event.json").read_text())
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    obj = event["object"]
    bank = ObjectBank(protocol["data_root"], config, object_ids=[obj["id"]], scales=[obj["scale"]])
    reference = PaperTaskEnv(bank, evaluation=True)
    model, data, world = reference.model, reference.data, event["world"]
    path = args.capture / "surface_peak_snapshot.npz"
    with np.load(path) as saved:
        for key in saved.files:
            if key.startswith("model.") and key not in ("model.geom_dataid", "model.geom_matid"):
                name = key.split(".", 1)[1]
                target = getattr(model, name)
                target[:] = saved[key][world].reshape(target.shape)
        set_recorded_object_geometry(model, bank.object_geoms, bank.variants[0])
        data.qpos[:] = saved["data.qpos"][world]
        data.qvel[:] = saved["data.qvel"][world]
        data.ctrl[:] = saved["data.ctrl"][world]
        mujoco.mj_fwdPosition(model, data)
        n = int(saved["data.nacon"][0])
        chosen = np.flatnonzero(saved["data.contact.worldid"][:n] == world)
        contacts = {name: saved[f"data.contact.{name}"][chosen]
                    for name in ("geom", "dist", "pos", "frame")}
        body_position = saved["data.xpos"][world]
        body_rotation = saved["data.xmat"][world]
    hands, object_body = set(reference.index.contact_bodies), reference.index.object_body
    geom = bank.object_geoms[0]
    mesh = int(model.geom_dataid[geom])
    va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    vertices = model.mesh_vert[va:va + vn] @ rotation.reshape(3, 3).T + model.geom_pos[geom]
    triangles = vertices[model.mesh_face[fa:fa + fn]]
    rows = []
    for i, (ga, gb) in enumerate(contacts["geom"]):
        ba, bb = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
        if not ((ba in hands and bb == object_body) or (bb in hands and ba == object_body)):
            continue
        if contacts["dist"][i] > 0:
            continue
        hand, hand_geom, sign = (ba, ga, 1) if ba in hands else (bb, gb, -1)
        normal = sign * contacts["frame"][i, 0]
        midpoint, distance = contacts["pos"][i], contacts["dist"][i]
        hand_point, object_point = (midpoint - 0.5 * distance * normal,
                                    midpoint + 0.5 * distance * normal)
        surface = reference.surfaces.surfaces[int(hand_geom)]
        local_points = [(body_rotation[hand].T @ (p - body_position[hand]))
                        for p in (midpoint, hand_point)]
        cad_distances = [nearest_triangle(p, surface.vertices[surface.faces])[0]
                         for p in local_points]
        object_local = body_rotation[object_body].T @ (object_point - body_position[object_body])
        obj_distance = nearest_triangle(object_local, triangles)[0]
        hand_accepted = bool(reference.surfaces.contains(data, hand_geom, hand_point, normal))
        rows.append({"hand_link": model.body(hand).name, "depth_mm": -float(distance) * 1000,
                     "hand_midpoint_CAD_distance_mm": cad_distances[0] * 1000,
                     "hand_witness_CAD_distance_mm": cad_distances[1] * 1000,
                     "object_witness_CAD_distance_mm": obj_distance * 1000,
                     "original_midpoint_accepted": bool(reference.surfaces.contains(
                         data, hand_geom, midpoint, normal)),
                     "hand_witness_accepted": hand_accepted,
                     "both_witnesses_near_CAD": bool(hand_accepted and obj_distance
                                                     <= reference.surfaces.tolerance)})
    cpu_depths = []
    for contact in data.contact:
        ba, bb = (int(model.geom_bodyid[int(g)]) for g in contact.geom)
        if (ba in hands and bb == object_body) or (bb in hands and ba == object_body):
            cpu_depths.append(-float(contact.dist) * 1000)
    report = {"scope": __doc__, "event": event,
              "GPU_hand_object_depth_max_mm": max(r["depth_mm"] for r in rows),
              "CPU_hand_object_depth_max_mm": max(cpu_depths, default=0),
              "CPU_GPU_body_position_difference_max_m": float(
                  abs(data.xpos - body_position).max()),
              "candidate_CAD_tolerance_mm": reference.surfaces.tolerance * 1000,
              "covered_links_original_midpoint": len({r["hand_link"] for r in rows
                                                        if r["original_midpoint_accepted"]}),
              "covered_links_both_witnesses": len({r["hand_link"] for r in rows
                                                     if r["both_witnesses_near_CAD"]}),
              "mimic_errors_rad": {child: float(data.qpos[model.joint(child).qposadr[0]]
                                                - data.qpos[model.joint(parent).qposadr[0]])
                                     for child, parent in MIMIC_JOINTS},
              "GPU_contacts_against_original_CAD": sorted(rows, key=lambda r: -r["depth_mm"]),
              "limitations": [
                  "CPU recomputes collision geometry only, not original GPU forces or dynamics.",
                  "CAD distances are unsigned; they do not establish signed surface penetration.",
                  "A single snapshot cannot establish the cause of every training anomaly."],
              "script_sha256": sha256(Path(__file__))}
    (args.capture / "surface_snapshot_inspection.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
