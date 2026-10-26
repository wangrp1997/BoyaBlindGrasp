"""Measure a fixed closed hand CAD/object pair throughout a saved CPU replay.

Both source surfaces are sampled at the stated spacing at every saved 1 ms
state. Axis-aligned bounding boxes only cull points certainly outside the other
mesh. Reports surface intrusion, not global minimum translation distance.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from audit_captured_cad_overlap import obj_mesh, sample_surface, topology

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import RobotIndex, repository_root


@wp.kernel
def query(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), distances: wp.array(dtype=float),
          ambiguity: wp.array(dtype=float)):
    i = wp.tid()
    a = wp.mesh_query_point(mesh, points[i], 10.0)
    b = wp.mesh_query_point_sign_winding_number(mesh, points[i], 10.0)
    distances[i] = wp.nan
    if a.result and b.result:
        nearest = wp.mesh_eval_position(mesh, a.face, a.u, a.v)
        distance = wp.length(points[i] - nearest)
        distances[i] = distance * a.sign
        ambiguity[i] = distance if (a.sign < 0.0) != (b.sign < 0.0) else 0.0


def measure(points, mesh, bounds):
    mask = ((points >= bounds[0]) & (points <= bounds[1])).all(-1)
    points = points[mask]
    if not len(points):
        return 0.0, 0.0, 0
    source = wp.array(points, dtype=wp.vec3, device="cuda:0")
    d = wp.empty(len(points), dtype=float, device="cuda:0")
    ambiguous = wp.zeros(len(points), dtype=float, device="cuda:0")
    wp.launch(query, len(points), inputs=[mesh.id, source, d, ambiguous], device="cuda:0")
    values = d.numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("Incomplete signed surface query")
    return float(np.maximum(-values, 0).max()), float(ambiguous.numpy().max()), len(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--hand-geom", default="boya_collision_11")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spacing-mm", type=float, default=0.5)
    args = parser.parse_args()
    event = json.loads((args.capture / "surface_peak_event.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    assets = json.loads((args.capture / "assets.json").read_text())
    entry = event["object"]
    center = next(r["translation"] for r in assets["source_frame_centers"]
                  if r["id"] == entry["id"] and r["scale"] == entry["scale"])
    root = Path(protocol["data_root"]) / "ycb"
    manifest = json.loads((root / "manifest.json").read_text())
    source = root / next(r["mesh"] for r in manifest["objects"] if r["id"] == entry["id"])
    if sha256(source) != entry["source_sha256"]:
        raise ValueError("Source CAD hash mismatch")
    vertices, faces = obj_mesh(source)
    object_vertices = vertices * entry["scale"] - center
    model = mujoco.MjModel.from_xml_path(str(repository_root() / "assets/scene.xml"))
    index = RobotIndex(model)
    geom = model.geom(args.hand_geom).id
    body = int(model.geom_bodyid[geom])
    mesh = int(model.geom_dataid[geom])
    va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    hand_vertices = model.mesh_vert[va:va + vn].astype(float) @ rotation.reshape(3, 3).T
    hand_vertices += model.geom_pos[geom]
    hand_faces = model.mesh_face[fa:fa + fn].copy()
    topologies = {"hand": topology(hand_vertices, hand_faces),
                  "object": topology(object_vertices, faces)}
    if any(value for row in topologies.values() for value in row.values()):
        raise ValueError(f"Closed original CAD required: {topologies}")
    spacing = args.spacing_mm / 1000
    hand_samples = sample_surface(hand_vertices, hand_faces, spacing)
    object_samples = sample_surface(object_vertices, faces, spacing)
    with np.load(args.trajectory) as trajectory:
        states = trajectory["qpos"].copy()
    replay_report = json.loads((args.trajectory.parent / "report.json").read_text())
    dt = replay_report.get("physics_dt_s", protocol.get("physics_dt", 0.001))
    transforms = []
    data = mujoco.MjData(model)
    for state in states:
        data.qpos[:] = state
        mujoco.mj_kinematics(model, data)
        hand_rotation = data.xmat[body].reshape(3, 3)
        object_rotation = data.xmat[index.object_body].reshape(3, 3)
        transforms.append((hand_rotation.T @ object_rotation,
                           hand_rotation.T @ (data.xpos[index.object_body] - data.xpos[body])))
    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    wp.init()
    meshes = []
    for v, f in ((hand_vertices, hand_faces), (object_vertices, faces)):
        meshes.append(wp.Mesh(points=wp.array(v, dtype=wp.vec3, device="cuda:0"),
                              indices=wp.array(f.ravel(), dtype=int, device="cuda:0"),
                              support_winding_number=True))
    bounds = [(v.min(0) - 1e-6, v.max(0) + 1e-6) for v in (hand_vertices, object_vertices)]
    rows = []
    for i, (rot, translation) in enumerate(transforms):
        # rot and translation map object-local points into the hand body frame.
        hand_local_object = (hand_samples - translation) @ rot
        object_local_hand = object_samples @ rot.T + translation
        a = measure(hand_local_object, meshes[1], bounds[1])
        b = measure(object_local_hand, meshes[0], bounds[0])
        rows.append([a[0] * 1000, b[0] * 1000, max(a[1], b[1]) * 1000, a[2], b[2]])
        if i % 50 == 0:
            print(json.dumps({"frame": i, "depths_mm": rows[-1][:3]}), flush=True)
    values = np.array(rows)
    report = {"scope": __doc__, "capture": str(args.capture),
              "trajectory": str(args.trajectory), "trajectory_sha256": sha256(args.trajectory),
              "source_sha256": sha256(__file__), "hand_geom": args.hand_geom,
              "object": entry, "topology": topologies, "frames": len(states),
              "dt_s": dt, "spacing_mm": args.spacing_mm,
              "hand_surface_in_object_max_mm": float(values[:, 0].max()),
              "object_surface_in_hand_max_mm": float(values[:, 1].max()),
              "sign_disagreement_distance_max_mm": float(values[:, 2].max()),
              "conditional_surface_cover_upper_mm": float(values[:, :3].max() + args.spacing_mm),
              "rows_columns": ["hand_in_object_mm", "object_in_hand_mm", "sign_ambiguity_mm",
                               "hand_queries", "object_queries"], "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
