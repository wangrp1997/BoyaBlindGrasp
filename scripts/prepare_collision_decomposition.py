"""Prepare versioned collision proxies; never edit original dataset files.

CoACD is an optional offline tool. Install it into a separate --tool-path with
--no-deps; the runtime training environment needs only the generated assets.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256


def decompose(job):
    entry, root, output, tool_path, threshold = job
    if tool_path:
        sys.path.insert(0, str(tool_path))
    import coacd

    if version("coacd") != "1.0.7":
        raise ValueError("This proxy mode was audited with CoACD 1.0.7")
    source = root / entry["mesh"]
    if sha256(source) != entry["mesh_sha256"]:
        raise ValueError(f"Source hash mismatch: {source}")
    destination = output / entry["id"]
    record = destination / "entry.json"
    if record.exists():
        previous = json.loads(record.read_text())
        if (
            previous["source_sha256"] != entry["mesh_sha256"]
            or previous["parameters"]["threshold"] != threshold
        ):
            raise ValueError("Existing collision proxy has different provenance")
        for piece in previous["pieces"]:
            if sha256(output / piece["file"]) != piece["sha256"]:
                raise ValueError("Existing collision proxy hash mismatch")
        return previous
    # Recover source coordinates after MuJoCo's mesh centering/principal axes.
    spec = mujoco.MjSpec()
    spec.add_mesh(name="source", file=str(source.resolve()))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="source")
    model = spec.compile()
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[0])
    vertices = model.mesh_vert.astype(float) @ rotation.reshape(3, 3).T + model.geom_pos[0]
    started = time.monotonic()
    coacd.set_log_level("warn")
    pieces = coacd.run_coacd(
        coacd.Mesh(vertices, model.mesh_face), threshold=threshold, max_convex_hull=-1, seed=0
    )
    if not pieces:
        raise RuntimeError(f"Empty collision decomposition: {entry['id']}")
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for index, (points, triangles) in enumerate(pieces):
        path = destination / f"convex_piece_{index:04}.obj"
        lines = ["v " + " ".join(f"{x:.17g}" for x in point) for point in points]
        lines.extend("f " + " ".join(str(int(x) + 1) for x in face) for face in triangles)
        path.write_text("\n".join(lines) + "\n")
        records.append(
            {
                "file": str(path.relative_to(output)),
                "sha256": sha256(path),
                "vertices": len(points),
                "faces": len(triangles),
            }
        )
    result = {
        "object_id": entry["id"],
        "source_sha256": sha256(source),
        "tool": "coacd",
        "tool_version": "1.0.7",
        "source_coordinates": True,
        "parameters": {"threshold": threshold, "max_convex_hull": -1, "seed": 0},
        "seconds": time.monotonic() - started,
        "pieces": records,
    }
    record.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({"object": entry["id"], "pieces": len(pieces), "seconds": result["seconds"]}),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool-path", type=Path)
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.threshold < 1:
        parser.error("Positive workers and a concavity threshold in (0,1) required")
    os.environ["OMP_NUM_THREADS"] = "1"
    root = args.data_root.resolve() / "ycb"
    available = json.loads((root / "manifest.json").read_text())["objects"]
    entries = [
        e for e in available if e.get("mesh") and (not args.objects or e["id"] in args.objects)
    ]
    if args.objects and set(args.objects) != {e["id"] for e in entries}:
        parser.error("Unknown source object")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (e, root, args.output, args.tool_path.resolve() if args.tool_path else None, args.threshold)
        for e in entries
    ]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(decompose, jobs):
            results.append(result)
    manifest = {
        "mode": "coacd_v1",
        "original_dataset_modified": False,
        "source_manifest_sha256": sha256(root / "manifest.json"),
        "generator_sha256": sha256(__file__),
        "objects": results,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {"objects": len(results), "maximum_pieces": max(len(r["pieces"]) for r in results)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
