"""Audit whether sampled initial convex hull orientations are stable face supports.

For each compiled convex hull, project its unchanged center of mass onto each
facet. A facet whose COM projection lies inside its triangle can support the
body in static equilibrium when that facet is placed horizontally. This is a
geometric diagnostic, not a change to the task's initial pose distribution.
"""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank


def stable_faces(bank, variant):
    start = bank.model.mesh_vertadr[variant.mesh_id]
    count = bank.model.mesh_vertnum[variant.mesh_id]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, variant.geom["geom_quat"])
    vertices = (np.asarray(bank.model.mesh_vert[start:start + count], dtype=float)
                @ rotation.reshape(3, 3).T + variant.geom["geom_pos"])
    hull = ConvexHull(vertices)
    center = np.asarray(variant.body["body_ipos"])
    normals = hull.equations[:, :3]
    distance = normals @ center + hull.equations[:, 3]
    if distance.max() > 1e-8:
        raise ValueError("Source center of mass is outside its convex collision hull")
    projection = center - distance[:, None] * normals
    a, b, c = (vertices[hull.simplices[:, index]] for index in range(3))
    e0, e1, p = b - a, c - a, projection - a
    def dot(left, right):
        return np.einsum("ij,ij->i", left, right)

    d00, d01, d11, d20, d21 = dot(e0, e0), dot(e0, e1), dot(e1, e1), dot(p, e0), dot(p, e1)
    denominator = d00 * d11 - d01 * d01
    safe = np.where(denominator > 0, denominator, 1)
    u = (d11 * d20 - d01 * d21) / safe
    v = (d00 * d21 - d01 * d20) / safe
    stable = (denominator > 0) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    margins = []
    for first, second in ((a, b), (b, c), (c, a)):
        edge = second - first
        margins.append(np.linalg.norm(np.cross(projection - first, edge), axis=-1)
                       / np.maximum(np.linalg.norm(edge, axis=-1), 1e-30))
    ratios = np.min(margins, axis=0) / np.maximum(-distance, 1e-30)
    return normals[stable], {
        "compiled_hull_vertices": len(hull.vertices),
        "compiled_hull_facets": len(hull.simplices),
        "stable_triangles": int(stable.sum()),
        "COM_max_signed_hull_distance_m": float(distance.max()),
        "stable_face_margin_ratios": ratios[stable].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=Path("runs/pose_gate_support_4096_20261025"))
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    source = json.loads((args.run / "report.json").read_text())
    bank = ObjectBank(args.data_root, json.loads((args.run / "configuration.json").read_text()))
    choices = np.load(args.run / "variant_index.npy")
    initial = np.load(args.run / "initial_world_state.npz")
    cache, rows = {}, []
    for row in source["per_world"]:
        if not row["strict_gate_failed"]:
            continue
        world = row["world"]
        choice = int(choices[world])
        variant = bank.variants[choice]
        if choice not in cache:
            cache[choice] = stable_faces(bank, variant)
        normals, summary = cache[choice]
        quaternion = initial["qpos"][world, -4:].astype(float)
        quaternion /= np.linalg.norm(quaternion)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quaternion)
        angle = np.rad2deg(np.arccos(np.clip(-normals @ rotation.reshape(3, 3)[2], -1, 1)))
        compact = {key: value for key, value in summary.items()
                   if key != "stable_face_margin_ratios"}
        rows.append({"world": world, "object_id": variant.object_id, "scale": variant.scale,
                     "nearest_stable_facet_rotation_deg": float(angle.min()), **compact})
    report = {
        "scope": __doc__, "source_run": str(args.run),
        "source_report_sha256": sha256(args.run / "report.json"),
        "script_sha256": sha256(__file__), "results": rows,
        "limitations": ["Static convex geometry only; no friction or time integration test.",
                        "Coplanar facets are triangulated; barycentric tolerance is 1e-7.",
                        "Near a stable facet does not guarantee dynamically settling in 5 seconds.",
                        "Does not identify solver errors or modify object orientations."],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for object_id in sorted({row["object_id"] for row in rows}):
        selected = [row for row in rows if row["object_id"] == object_id]
        angles = [row["nearest_stable_facet_rotation_deg"] for row in selected]
        print(json.dumps({"object_id": object_id, "worlds": len(selected),
                          "angle_range_deg": [min(angles), max(angles)]}), flush=True)


if __name__ == "__main__":
    main()
