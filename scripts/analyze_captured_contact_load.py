"""Same-state contact and fixed-control load checks; no training model edits.

Compares the configured model, diagnostic triangle-outline repair, native exact
constraint inertia diagonal, and single-contact generation. Only the first is
the training model. Compact captures are geometry/load states, not PPO replays.
"""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.surfaces import nearest_triangle
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def outward_triangles(model):
    changed = []
    meshes = np.unique(model.geom_dataid[(model.geom_contype | model.geom_conaffinity) != 0])
    for mesh in meshes[meshes >= 0]:
        va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        center = model.mesh_vert[va:va + vn].astype(float).mean(0)
        first, count = int(model.mesh_polyadr[mesh]), int(model.mesh_polynum[mesh])
        for poly in range(first, first + count):
            start, n = int(model.mesh_polyvertadr[poly]), int(model.mesh_polyvertnum[poly])
            if n != 3:
                continue
            ids = model.mesh_polyvert[start:start + n]
            midpoint = model.mesh_vert[va + ids].astype(float).mean(0)
            if model.mesh_polynormal[poly] @ (midpoint - center) < -1e-8:
                model.mesh_polyvert[start:start + n] = ids[::-1].copy()
                model.mesh_polynormal[poly] *= -1
                changed.append(poly)
    return changed


def contact_rows(model, data, pair):
    rows = []
    for index, contact in enumerate(data.contact):
        if set(map(int, contact.geom)) != pair:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        address = int(contact.efc_address)
        rows.append({
            "depth_mm": -float(contact.dist) * 1000,
            "normal": contact.frame[:3].tolist(),
            "force_in_contact_frame": force.tolist(),
            "efc_address": address,
            "efc_D": float(data.efc_D[address]) if address >= 0 else None,
            "efc_aref": float(data.efc_aref[address]) if address >= 0 else None,
        })
    return rows


def winding(point, triangles):
    a, b, c = (triangles[:, i] - point for i in range(3))
    na, nb, nc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (na * nb * nc + np.einsum("ij,ij->i", a, b) * nc
                   + np.einsum("ij,ij->i", b, c) * na
                   + np.einsum("ij,ij->i", c, a) * nb)
    return float(np.arctan2(numerator, denominator).sum() / (2 * np.pi))


def original_cad_evidence(env, data, pair):
    model = env.model
    geom = env.bank.object_geoms[1]
    mesh = int(model.geom_dataid[geom])
    va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    vertices = model.mesh_vert[va:va + vn].astype(float)
    triangles = vertices[model.mesh_face[fa:fa + fn]]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    world = vertices @ rotation.T + data.geom_xpos[geom]
    table = model.geom("table").id
    table_top = float(data.geom_xpos[table, 2] + model.geom_size[table, 2])
    result = {"original_object_below_table_mm": float(max(0, table_top - world[:, 2].min()) * 1000),
              "object_velocity": data.qvel[-6:].tolist(), "contact_midpoints": []}
    contacts = [c for c in data.contact if set(map(int, c.geom)) == pair]
    for contact in sorted(contacts, key=lambda c: c.dist)[:2]:
        hand = next((g for g in pair
                     if int(model.geom_bodyid[g]) in env.index.contact_bodies), None)
        if hand is None:
            continue
        surface = env.surfaces.surfaces[hand]
        point = data.xmat[surface.body].reshape(3, 3).T @ (contact.pos - data.xpos[surface.body])
        object_point = rotation.T @ (contact.pos - data.geom_xpos[geom])
        hand_triangles = surface.vertices[surface.faces]
        result["contact_midpoints"].append({
            "depth_mm": -float(contact.dist) * 1000,
            "hand_CAD_distance_mm": nearest_triangle(point, hand_triangles)[0] * 1000,
            "object_CAD_distance_mm": nearest_triangle(object_point, triangles)[0] * 1000,
            "hand_winding": winding(point, hand_triangles),
            "object_winding": winding(object_point, triangles),
            "scope": "winding evidence alone does not validate mesh closure or orientation",
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, args.output.with_suffix(".source.py"))
    config = json.loads((args.captures[0] / "configuration.json").read_text())
    protocol = json.loads((args.captures[0] / "protocol.json").read_text())
    bank = ObjectBank(protocol["data_root"], config)
    env = PaperTaskEnv(bank, evaluation=True)
    model, data = env.model, env.data
    original_normals = model.mesh_polynormal.copy()
    original_loops = model.mesh_polyvert.copy()
    original_solref, original_solimp = model.geom_solref.copy(), model.geom_solimp.copy()
    enable, disable = model.opt.enableflags, model.opt.disableflags
    reports = []
    for capture in args.captures:
        event = json.loads((capture / "surface_peak_event.json").read_text())
        world = event.get("snapshot_world", event["world"])
        with np.load(capture / "surface_peak_snapshot.npz") as saved:
            for key in saved.files:
                if key.startswith("model."):
                    field = getattr(model, key.split(".", 1)[1])
                    field[:] = saved[key][world].reshape(field.shape)
            slots = list(bank.proxies.geoms)
            active = model.geom_dataid[slots] >= 0
            model.geom_contype[slots] = active.astype(np.int32)
            model.geom_conaffinity[slots] = active.astype(np.int32) * 3
            model.geom_dataid[slots] = np.where(active, model.geom_dataid[slots],
                                               model.geom_dataid[slots[0]])
            model.geom_sameframe[:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
            mujoco.mj_setConst(model, data)
            state = {name: saved["data." + name][world].copy()
                     for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
                     if "data." + name in saved}
            count = int(saved["data.nacon"][0])
            selected = np.flatnonzero(saved["data.contact.worldid"][:count] == world)
            geoms = saved["data.contact.geom"][selected]
            distances = saved["data.contact.dist"][selected]
            chosen = []
            for i, (ga, gb) in enumerate(geoms):
                bodies = set(map(int, model.geom_bodyid[[ga, gb]]))
                if event.get("category") == "object_table":
                    include = env.index.object_body in bodies and model.geom("table").id in (ga, gb)
                else:
                    include = (env.index.object_body in bodies
                               and bool(bodies & set(env.index.contact_bodies)))
                if include:
                    chosen.append(i)
            index = min(chosen, key=lambda i: distances[i])
            pair = set(map(int, geoms[index]))
            gpu_positions = saved["data.geom_xpos"][world].copy()
        report = {"capture": str(capture), "event": event,
                  "pair": [model.geom(i).name for i in sorted(pair)],
                  "GPU_pair_max_depth_mm": -float(distances[index]) * 1000, "cases": {}}
        for mode in ("configured", "outward_triangles", "exact_diagonal", "no_multiccd",
                     "reference_normal_contact"):
            model.mesh_polynormal[:] = original_normals
            model.mesh_polyvert[:] = original_loops
            model.geom_solref[:], model.geom_solimp[:] = original_solref, original_solimp
            model.opt.enableflags, model.opt.disableflags = enable, disable
            if mode == "outward_triangles":
                repaired = outward_triangles(model)
            if mode == "exact_diagonal":
                model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
            if mode == "no_multiccd":
                model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            if mode == "reference_normal_contact":
                # DGB hand normal-contact values, applied to active colliders as a
                # diagnostic adaptation. No noslip/friction/PD/timestep changes.
                collision = (model.geom_contype | model.geom_conaffinity) != 0
                model.geom_solref[collision] = [0.005, 1.0]
                model.geom_solimp[collision, :3] = [0.5, 0.99, 0.0001]
            mujoco.mj_resetData(model, data)
            for name, value in state.items():
                getattr(data, name)[:] = value
            mujoco.mj_forward(model, data)
            a, b = sorted(pair)
            row = {"contacts": contact_rows(model, data, pair),
                   "distance_query_mm": float(mujoco.mj_geomDistance(
                       model, data, a, b, 1.0, None)) * 1000,
                   "geom_position_difference_m": float(abs(data.geom_xpos - gpu_positions).max()),
                   "qfrc_actuator": data.qfrc_actuator.tolist(),
                   "qfrc_constraint": data.qfrc_constraint.tolist()}
            if mode == "configured":
                report["original_CAD_evidence"] = original_cad_evidence(env, data, pair)
            if mode == "outward_triangles":
                row["triangles_repaired"] = len(repaired)
            if mode != "no_multiccd":
                depths, normals, speeds = [], [], []
                for _ in range(args.steps):
                    mujoco.mj_step(model, data)
                    contacts = contact_rows(model, data, pair)
                    depths.append(max((c["depth_mm"] for c in contacts), default=0))
                    normals.append(max((abs(c["force_in_contact_frame"][0])
                                        for c in contacts), default=0))
                    speeds.append(float(np.linalg.norm(data.qvel[-6:-3])))
                row["fixed_control_response"] = {
                    "steps": args.steps, "dt": model.opt.timestep,
                    "pair_max_depth_mm": max(depths), "pair_final_depth_mm": depths[-1],
                    "pair_tail_max_depth_mm": max(depths[-min(100, len(depths)):]),
                    "normal_force_max_N": max(normals), "object_speed_max_m_s": max(speeds),
                }
            report["cases"][mode] = row
        reports.append(report)
        print(json.dumps({"event": event, "pair": report["pair"], "cases": {
            mode: {"depths_mm": [r["depth_mm"] for r in row["contacts"]],
                   "response": row.get("fixed_control_response")}
            for mode, row in report["cases"].items()}}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scope": __doc__, "reports": reports,
                                      "source_sha256": sha256(__file__)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
