"""Check the saved deepest GPU contacts against CPU hulls and both original CADs."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.collision_proxies import proxy_mode
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import MIMIC_JOINTS
from boya_blind_grasp.surfaces import nearest_triangle
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.visualization import set_recorded_object_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--save-pair-case", action="store_true")
    args = parser.parse_args()
    event = json.loads((args.capture / "surface_peak_event.json").read_text())
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    obj = event["object"]
    full_library = proxy_mode(config["objects"]) == "coacd_v1"
    bank = (
        ObjectBank(protocol["data_root"], config)
        if full_library
        else ObjectBank(
            protocol["data_root"], config, object_ids=[obj["id"]], scales=[obj["scale"]]
        )
    )
    reference = PaperTaskEnv(bank, evaluation=True)
    model, data = reference.model, reference.data
    world = event.get("snapshot_world", event["world"])
    path = args.capture / "surface_peak_snapshot.npz"
    with np.load(path) as saved:
        for key in saved.files:
            if key.startswith("model.") and (
                full_library or key not in ("model.geom_dataid", "model.geom_matid")
            ):
                name = key.split(".", 1)[1]
                target = getattr(model, name)
                target[:] = saved[key][world].reshape(target.shape)
        if full_library:
            # Native CPU mesh IDs cannot be -1; turn unused slots off without
            # changing any active geometry or original GPU float32 transforms.
            padding = (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_dataid < 0)
            slots = list(bank.proxies.geoms)
            active = model.geom_dataid[slots]
            model.geom_contype[slots] = (active >= 0).astype(np.int32)
            model.geom_conaffinity[slots] = 3 * (active >= 0).astype(np.int32)
            model.geom_dataid[padding] = active[active >= 0][0]
            model.geom_contype[padding] = 0
            model.geom_conaffinity[padding] = 0
            model.geom_sameframe[:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        else:
            set_recorded_object_geometry(model, bank.object_geoms, bank.variants[0])
        if full_library:
            mujoco.mj_setConst(model, data)
        data.qpos[:] = saved["data.qpos"][world]
        data.qvel[:] = saved["data.qvel"][world]
        data.ctrl[:] = saved["data.ctrl"][world]
        mujoco.mj_fwdPosition(model, data)
        n = int(saved["data.nacon"][0])
        chosen = np.flatnonzero(saved["data.contact.worldid"][:n] == world)
        contacts = {
            name: saved[f"data.contact.{name}"][chosen] for name in ("geom", "dist", "pos", "frame")
        }
        body_position = saved["data.xpos"][world]
        body_rotation = saved["data.xmat"][world]
        geom_position = saved["data.geom_xpos"][world]
        geom_rotation = saved["data.geom_xmat"][world]
    hands, object_body = set(reference.index.contact_bodies), reference.index.object_body
    geom = bank.object_geoms[1]
    mesh = int(model.geom_dataid[geom])
    va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    triangles = model.mesh_vert[va : va + vn][model.mesh_face[fa : fa + fn]].astype(float)
    object_rotation = data.geom_xmat[geom].reshape(3, 3)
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
        hand_point, object_point = (
            midpoint - 0.5 * distance * normal,
            midpoint + 0.5 * distance * normal,
        )
        surface = reference.surfaces.surfaces[int(hand_geom)]
        local_points = [
            (body_rotation[hand].T @ (p - body_position[hand])) for p in (midpoint, hand_point)
        ]
        cad_distances = [
            nearest_triangle(p, surface.vertices[surface.faces])[0] for p in local_points
        ]
        object_local = object_rotation.T @ (object_point - data.geom_xpos[geom])
        obj_distance = nearest_triangle(object_local, triangles)[0]
        hand_accepted = bool(reference.surfaces.contains(data, hand_geom, hand_point, normal))
        pair_distance = mujoco.mj_geomDistance(model, data, int(ga), int(gb), 1.0, None)
        rows.append(
            {
                "hand_link": model.body(hand).name,
                "depth_mm": -float(distance) * 1000,
                "collision_geoms": [model.geom(int(g)).name for g in (ga, gb)],
                "CPU_same_pair_depth_mm": -float(pair_distance) * 1000,
                "hand_midpoint_CAD_distance_mm": cad_distances[0] * 1000,
                "hand_witness_CAD_distance_mm": cad_distances[1] * 1000,
                "object_witness_CAD_distance_mm": obj_distance * 1000,
                "original_midpoint_accepted": bool(
                    reference.surfaces.contains(data, hand_geom, midpoint, normal)
                ),
                "hand_witness_accepted": hand_accepted,
                "both_witnesses_near_CAD": bool(
                    hand_accepted and obj_distance <= reference.surfaces.tolerance
                ),
            }
        )
    if args.save_pair_case:
        peak = min(
            range(len(contacts["dist"])),
            key=lambda i: (
                contacts["dist"][i]
                if set(int(model.geom_bodyid[g]) for g in contacts["geom"][i]) & hands
                and object_body in model.geom_bodyid[contacts["geom"][i]]
                else 1
            ),
        )
        expected_vertices = {}
        root = ET.Element("mujoco")
        ET.SubElement(root, "option", timestep="0.001", gravity="0 0 0")
        assets, worldbody = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
        for side, geom_id in enumerate(contacts["geom"][peak]):
            mesh_id = int(model.geom_dataid[geom_id])
            va, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
            fa, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
            expected_vertices[f"geom_{side}"] = (
                model.mesh_vert[va : va + vn].astype(float)
                @ data.geom_xmat[geom_id].reshape(3, 3).T
                + data.geom_xpos[geom_id]
            )
            path = args.capture / f"pair_mesh_{side}.obj"
            path.write_text(
                "".join(
                    "v " + " ".join(format(float(x), ".17g") for x in v) + "\n"
                    for v in model.mesh_vert[va : va + vn]
                )
                + "".join(
                    "f " + " ".join(str(int(x) + 1) for x in f) + "\n"
                    for f in model.mesh_face[fa : fa + fn]
                )
            )
            ET.SubElement(assets, "mesh", name=f"mesh_{side}", file=path.name)
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, data.geom_xmat[geom_id])
            body = ET.SubElement(
                worldbody,
                "body",
                name=f"body_{side}",
                pos=" ".join(map(str, data.geom_xpos[geom_id])),
                quat=" ".join(map(str, quaternion)),
            )
            ET.SubElement(body, "freejoint")
            ET.SubElement(body, "geom", name=f"geom_{side}", type="mesh", mesh=f"mesh_{side}")
        (args.capture / "pair_case.xml").write_text(ET.tostring(root, encoding="unicode"))
        np.savez_compressed(args.capture / "pair_expected_vertices.npz", **expected_vertices)
    cpu_depths = []
    for contact in data.contact:
        ba, bb = (int(model.geom_bodyid[int(g)]) for g in contact.geom)
        if (ba in hands and bb == object_body) or (bb in hands and ba == object_body):
            cpu_depths.append(-float(contact.dist) * 1000)
    peak_pair = next(
        row["collision_geoms"]
        for row in rows
        if row["depth_mm"] == max(r["depth_mm"] for r in rows)
    )
    peak_ids = {model.geom(name).id for name in peak_pair}
    algorithm_cases = {}
    original_flags = model.opt.disableflags
    for algorithm in ("current", "no_multiccd", "libccd"):
        model.opt.disableflags = original_flags
        if algorithm == "no_multiccd":
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        if algorithm == "libccd":
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        mujoco.mj_collision(model, data)
        chosen = [c for c in data.contact if set(map(int, c.geom)) == peak_ids]
        algorithm_cases[algorithm] = {
            "pair": peak_pair,
            "depths_mm": [-float(c.dist) * 1000 for c in chosen],
            "normals": [c.frame.reshape(3, 3)[0].tolist() for c in chosen],
            "ccd_iterations": model.opt.ccd_iterations,
            "ccd_tolerance": model.opt.ccd_tolerance,
        }
    model.opt.disableflags = original_flags
    report = {
        "scope": __doc__,
        "event": event,
        "same_pair_contact_algorithm_cases": algorithm_cases,
        "GPU_hand_object_depth_max_mm": max(r["depth_mm"] for r in rows),
        "CPU_hand_object_depth_max_mm": max(cpu_depths, default=0),
        "CPU_GPU_body_position_difference_max_m": float(abs(data.xpos - body_position).max()),
        "CPU_GPU_geom_position_difference_max_m": float(abs(data.geom_xpos - geom_position).max()),
        "CPU_GPU_geom_rotation_difference_max": float(
            abs(data.geom_xmat.reshape(-1, 3, 3) - geom_rotation).max()),
        "candidate_CAD_tolerance_mm": reference.surfaces.tolerance * 1000,
        "covered_links_original_midpoint": len(
            {r["hand_link"] for r in rows if r["original_midpoint_accepted"]}
        ),
        "covered_links_both_witnesses": len(
            {r["hand_link"] for r in rows if r["both_witnesses_near_CAD"]}
        ),
        "mimic_errors_rad": {
            child: float(
                data.qpos[model.joint(child).qposadr[0]] - data.qpos[model.joint(parent).qposadr[0]]
            )
            for child, parent in MIMIC_JOINTS
        },
        "GPU_contacts_against_original_CAD": sorted(rows, key=lambda r: -r["depth_mm"]),
        "limitations": [
            "CPU recomputes collision geometry only, not original GPU forces or dynamics.",
            "CAD distances are unsigned; they do not establish signed surface penetration.",
            "A single snapshot cannot establish the cause of every training anomaly.",
        ],
        "script_sha256": sha256(Path(__file__)),
    }
    (args.capture / "surface_snapshot_inspection.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
