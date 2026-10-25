"""Keep accurate source hulls and decompose only geometrically necessary models.

The point-to-source distance is 1-Lipschitz. A barycentric lattice with maximum
edge/n <= spacing covers every hull triangle within spacing. Its sampled maximum
plus that covering bound therefore bounds the complete hull's surface deviation.
All source models remain present. The original dataset is never written.
"""

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, load_config


@wp.kernel
def distances(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), output: wp.array(dtype=float)):
    i = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, points[i], 10.0)
    value = float(10.0)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        value = wp.length(points[i] - closest)
    output[i] = value


def maximum_distance(mesh, points):
    maximum = 0.0
    for start in range(0, len(points), 250000):
        batch = wp.array(points[start : start + 250000], dtype=wp.vec3, device="cuda:0")
        result = wp.empty(len(batch), dtype=float, device="cuda:0")
        wp.launch(distances, dim=len(batch), inputs=[mesh.id, batch, result], device="cuda:0")
        maximum = max(maximum, float(result.numpy().max(initial=0)))
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--proxies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-scale", type=float, default=1.2)
    parser.add_argument("--tolerance", type=float, default=0.002)
    args = parser.parse_args()
    config = load_config()
    bank = ObjectBank(args.data_root, config, scales=[1.0])
    manifest = json.loads(args.proxies.read_text())
    records = {r["object_id"]: r for r in manifest["objects"]}
    args.output.mkdir(parents=True, exist_ok=False)
    rows, selected = [], []
    source_manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    sources = {e["id"]: e for e in source_manifest["objects"] if e.get("mesh")}
    spacing = 0.0005 / args.maximum_scale
    wp.init()
    for variant in bank.variants:
        vertices = variant.vertices
        mesh = variant.mesh_id
        fa, fn = bank.model.mesh_faceadr[mesh], bank.model.mesh_facenum[mesh]
        faces = bank.model.mesh_face[fa : fa + fn]
        source = wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device="cuda:0"),
            indices=wp.array(faces.ravel(), dtype=int, device="cuda:0"),
        )
        hull = ConvexHull(vertices)
        triangles = vertices[hull.simplices]
        coarse = maximum_distance(source, triangles.mean(1))
        sampled, count, upper = coarse, len(triangles), None
        if coarse * args.maximum_scale <= args.tolerance:
            blocks = []
            for triangle in triangles:
                edge = np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1).max()
                n = max(1, int(np.ceil(edge / spacing)))
                indices = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)])
                uv = indices / n
                blocks.append(
                    triangle[0]
                    + uv[:, 0, None] * (triangle[1] - triangle[0])
                    + uv[:, 1, None] * (triangle[2] - triangle[0])
                )
            points = np.vstack(blocks)
            sampled = maximum_distance(source, points)
            count = len(points)
            upper = (sampled + spacing) * args.maximum_scale + 1e-7
        use_hull = upper is not None and upper <= args.tolerance
        record = copy.deepcopy(records[variant.object_id])
        destination = args.output / variant.object_id
        destination.mkdir()
        if use_hull:
            src = args.data_root / "ycb" / sources[variant.object_id]["mesh"]
            dst = destination / "source_hull.obj"
            shutil.copyfile(src, dst)
            record["pieces"] = [{"file": str(dst.relative_to(args.output)), "sha256": sha256(dst)}]
            record["tool"] = "original source hull; decomposition unnecessary within bound"
        else:
            for piece in record["pieces"]:
                src = args.proxies.parent / piece["file"]
                dst = destination / Path(piece["file"]).name
                shutil.copyfile(src, dst)
                piece["file"] = str(dst.relative_to(args.output))
        row = {
            "object_id": variant.object_id,
            "representation": "source_hull" if use_hull else "coacd",
            "samples": count,
            "sampled_source_gap_mm": sampled * 1000,
            "maximum_scale": args.maximum_scale,
            "complete_surface_gap_upper_bound_mm": None if upper is None else upper * 1000,
            "pieces": len(record["pieces"]),
        }
        record["selection"] = row
        rows.append(row)
        selected.append(record)
        print(json.dumps(row), flush=True)
    manifest.update(
        objects=selected,
        selection={
            "script_sha256": sha256(__file__),
            "tolerance_m": args.tolerance,
            "source_proxy_manifest_sha256": sha256(args.proxies),
            "maximum_scale": args.maximum_scale,
            "criterion": "sampled surface distance plus conservative triangle covering bound",
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "selection.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
