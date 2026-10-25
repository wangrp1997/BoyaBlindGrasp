"""Check support diagnostics at identical CPU/Warp states and audit polygon normals."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256


def analyze(path, row):
    label = f"{row['object_id']}_{row['case']}"
    model = mujoco.MjModel.from_xml_path(str(path / f"{label}.xml"))
    data = mujoco.MjData(model)
    saved = np.load(path / f"{label}_warp.npz")
    states, contacts = saved["states"], saved["contacts"]
    missing = np.flatnonzero(contacts[..., 4].sum(-1) == 0)
    checked = []
    for step in missing:
        data.qpos[:], data.qvel[:] = states[step, :7], states[step, 7:]
        mujoco.mj_forward(model, data)
        checked.append({
            "step": int(step), "cpu_contact_count": data.ncon,
            "cpu_minimum_distance_m": min((c.dist for c in data.contact), default=None),
        })
    # Independent reconstruction of the final 0.2 s motion, including oscillation.
    last = states[-201:].astype(np.float64)
    quaternion = last[:, 3:7]
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    signs = np.where((quaternion * quaternion[0]).sum(-1, keepdims=True) >= 0, 1, -1)
    chord = np.linalg.norm(quaternion * signs - quaternion[0], axis=-1)
    angle = 4 * np.arcsin(np.clip(chord / 2, 0, 1))
    result = {"object_id": row["object_id"], "world": row["world"], "case": row["case"],
              "missing_contacts_at_identical_states": checked,
              "cpu_contact_present_when_warp_missing": sum(
                  item["cpu_contact_count"] > 0 for item in checked
              ),
              "tail_0p2s_max_displacement_mm": float(
                  np.linalg.norm(last[:, :3] - last[0, :3], axis=-1).max() * 1000
              ),
              "tail_0p2s_max_rotation_deg": float(np.rad2deg(angle.max()))}
    if not contacts[0, :, 4].any():
        return result
    data.qpos[:], data.qvel[:] = states[0, :7], states[0, 7:]
    mujoco.mj_forward(model, data)
    geom = model.geom("object_geom").id
    mesh = model.geom_dataid[geom]
    vertex_start, poly_start = model.mesh_vertadr[mesh], model.mesh_polyadr[mesh]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    normals = model.mesh_polynormal[poly_start:poly_start + model.mesh_polynum[mesh]]
    world = -normals @ rotation.T
    world /= np.linalg.norm(world, axis=-1, keepdims=True)
    normal = contacts[0, 0, 1:4].astype(np.float64)
    normal /= np.linalg.norm(normal)
    index = int(np.argmax(world @ normal))
    poly = poly_start + index
    start, count = model.mesh_polyvertadr[poly], model.mesh_polyvertnum[poly]
    vertices = model.mesh_vert[
        vertex_start + model.mesh_polyvert[start:start + count]
    ].astype(np.float64)
    vector_area = np.cross(vertices, np.roll(vertices, -1, axis=0)).sum(0)
    newell = vector_area / np.linalg.norm(vector_area)
    stored = model.mesh_polynormal[poly].astype(np.float64)
    stored /= np.linalg.norm(stored)
    result["initial_normal_audit"] = {
        "contact_normal": normal.tolist(), "nearest_mesh_polygon_index": index,
        "mesh_polygon_vertices": int(count),
        "opposed_mesh_normal_world": world[index].tolist(),
        "contact_mesh_normal_angle_deg": float(np.rad2deg(np.arccos(
            np.clip(normal @ world[index], -1, 1)
        ))),
        "stored_newell_normal_angle_deg": float(np.rad2deg(np.arccos(
            np.clip(newell @ stored, -1, 1)
        ))),
        "first_triangle_area_over_polygon_area": float(
            np.linalg.norm(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
            / np.linalg.norm(vector_area)
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh analysis output")
    results = []
    for path in args.runs:
        report = json.loads((path / "report.json").read_text())
        rows = [analyze(path, row) for row in report["results"]]
        results.append({"run": str(path), "results": rows})
        for row in rows:
            print(json.dumps({k: v for k, v in row.items()
                              if k != "missing_contacts_at_identical_states"}), flush=True)
    args.output.write_text(json.dumps({"runs": results, "script_sha256": sha256(Path(__file__))},
                                     indent=2) + "\n")


if __name__ == "__main__":
    main()
