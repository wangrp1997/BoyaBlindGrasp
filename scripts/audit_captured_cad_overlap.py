"""Sample both closed original CAD surfaces inside each other at a captured pose.

Reports surface penetration, not convex contact depth or a global translation
distance. A sampling cover bound is conditional on correct signed queries; GPU
floating-point and sign approximation errors are not rigorously enclosed.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import RobotIndex, repository_root


@wp.kernel
def signed_distance(mesh: wp.uint64, points: wp.array(dtype=wp.vec3),
                    output: wp.array(dtype=float), agreement: wp.array(dtype=int)):
    i = wp.tid()
    q = wp.mesh_query_point(mesh, points[i], 10.0)
    w = wp.mesh_query_point_sign_winding_number(mesh, points[i], 10.0)
    output[i] = wp.nan
    if q.result and w.result:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        output[i] = wp.length(points[i] - closest) * q.sign
        agreement[i] = int((q.sign < 0.0) == (w.sign < 0.0))


def obj_mesh(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(v) for v in fields[1:4]])
        if fields[0] == "f":
            ids = [int(v.split("/")[0]) for v in fields[1:]]
            ids = [v - 1 if v > 0 else len(vertices) + v for v in ids]
            faces.extend([[ids[0], ids[i], ids[i + 1]] for i in range(1, len(ids) - 1)])
    return np.array(vertices), np.array(faces, dtype=np.int32)


def topology(vertices, faces):
    _, ids = np.unique(vertices, axis=0, return_inverse=True)
    f = ids[faces]
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, inverse, count = np.unique(np.sort(edges, axis=1), axis=0,
                                  return_inverse=True, return_counts=True)
    balance = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    return {"boundary_edges": int((count == 1).sum()),
            "nonmanifold_edges": int((count > 2).sum()),
            "unbalanced_oriented_edges": int((balance != 0).sum())}


def sample_surface(vertices, faces, spacing):
    blocks = []
    for triangle in vertices[faces]:
        edge = np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1).max()
        n = max(1, int(np.ceil(edge / spacing)))
        grid = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)]) / n
        blocks.append(triangle[0] + grid[:, :1] * (triangle[1] - triangle[0])
                      + grid[:, 1:] * (triangle[2] - triangle[0]))
    return np.vstack(blocks)


def measure(vertices, faces, target, midpoint, spacing):
    points = np.vstack((sample_surface(vertices, faces, spacing), midpoint[None]))
    query = wp.array(points, dtype=wp.vec3, device="cuda:0")
    distance = wp.empty(len(points), dtype=float, device="cuda:0")
    agreement = wp.zeros(len(points), dtype=int, device="cuda:0")
    wp.launch(signed_distance, len(points), inputs=[target.id, query, distance, agreement],
              device="cuda:0")
    d, a = distance.numpy(), agreement.numpy().astype(bool)
    if not np.isfinite(d).all():
        raise RuntimeError("Incomplete original-CAD signed query")
    maximum = float(np.maximum(-d[:-1], 0).max())
    ambiguous = float(abs(d[:-1][~a[:-1]]).max(initial=0))
    return {"samples": len(points) - 1, "spacing_mm": spacing * 1000,
            "sampled_max_depth_mm": maximum * 1000,
            "conditional_cover_upper_mm": (max(maximum, ambiguous) + spacing) * 1000,
            "sign_disagreements": int((~a[:-1]).sum()),
            "sign_disagreement_max_distance_mm": ambiguous * 1000,
            "contact_midpoint_signed_distance_mm": float(d[-1]) * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spacing-mm", type=float, default=0.5)
    args = parser.parse_args()
    event = json.loads((args.capture / "surface_peak_event.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    assets_path = args.capture / "assets.json"
    if not assets_path.exists():
        assets_path = args.capture.parent.parent / "assets.json"
    assets = json.loads(assets_path.read_text())
    obj = event["object"]
    center = next(r["translation"] for r in assets["source_frame_centers"]
                  if r["id"] == obj["id"] and r["scale"] == obj["scale"])
    data_root = Path(protocol["data_root"]) / "ycb"
    manifest = json.loads((data_root / "manifest.json").read_text())
    source = data_root / next(e["mesh"] for e in manifest["objects"] if e["id"] == obj["id"])
    if sha256(source) != obj["source_sha256"]:
        raise ValueError("Original object source hash mismatch")
    model = mujoco.MjModel.from_xml_path(str(repository_root() / "assets/scene.xml"))
    index = RobotIndex(model)
    world = event.get("snapshot_world", event["world"])
    with np.load(args.capture / "surface_peak_snapshot.npz") as saved:
        count = int(saved["data.nacon"][0])
        chosen = []
        for i, pair in enumerate(saved["data.contact.geom"][:count]):
            if saved["data.contact.worldid"][i] != world:
                continue
            hand = next((int(g) for g in pair if g < model.ngeom
                         and int(model.geom_bodyid[g]) in index.contact_bodies), None)
            if hand is not None and any(g == model.geom("object_geom").id
                                        or g >= model.ngeom for g in pair):
                chosen.append((float(saved["data.contact.dist"][i]), i, hand))
        depth, i, hand = min(chosen)
        midpoint = saved["data.contact.pos"][i].astype(float)
        mesh = int(model.geom_dataid[hand])
        va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        hand_vertices = (model.mesh_vert[va:va + vn].astype(float)
                         @ saved["data.geom_xmat"][world, hand].T
                         + saved["data.geom_xpos"][world, hand])
        hand_faces = model.mesh_face[fa:fa + fn].copy()
        vertices, faces = obj_mesh(source)
        vertices = ((vertices * obj["scale"] - center)
                    @ saved["data.xmat"][world, index.object_body].T
                    + saved["data.xpos"][world, index.object_body])
    reports = {"hand": topology(hand_vertices, hand_faces), "object": topology(vertices, faces)}
    if any(value for r in reports.values() for value in r.values()):
        raise ValueError(f"Closed consistently oriented original CAD required: {reports}")
    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    wp.init()
    hand_mesh = wp.Mesh(points=wp.array(hand_vertices, dtype=wp.vec3, device="cuda:0"),
                        indices=wp.array(hand_faces.ravel(), dtype=int, device="cuda:0"),
                        support_winding_number=True)
    object_mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device="cuda:0"),
                          indices=wp.array(faces.ravel(), dtype=int, device="cuda:0"),
                          support_winding_number=True)
    result = {"scope": __doc__, "event": event, "hand_geom": model.geom(hand).name,
              "convex_contact_depth_mm": -depth * 1000, "topology": reports,
              "hand_surface_in_object": measure(hand_vertices, hand_faces, object_mesh,
                                                 midpoint, args.spacing_mm / 1000),
              "object_surface_in_hand": measure(vertices, faces, hand_mesh,
                                                 midpoint, args.spacing_mm / 1000),
              "source_sha256": sha256(__file__)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
