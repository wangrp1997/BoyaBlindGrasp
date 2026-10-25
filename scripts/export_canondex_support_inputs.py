"""Export recorded object hulls and physical initial states for CanonDex PhysX."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from analyze_reset_support import cpu_scene
from scipy.spatial import ConvexHull

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=Path("runs/remaining_reset_trace_support_4096_20261024")
    )
    parser.add_argument(
        "--data-root", type=Path, default=Path("/mnt/public/datasets/BoyaBlindGrasp")
    )
    parser.add_argument("--worlds", nargs="+", type=int, default=[863, 358, 3199, 595, 3177])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = args.run / "configuration.json"
    bank = ObjectBank(args.data_root, json.loads(configuration.read_text()))
    variants = np.load(args.run / "variant_index.npy")
    initial = np.load(args.run / "initial_world_state.npz")
    trace = np.load(args.run / "object_motion_1ms.npy", mmap_mode="r")
    manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    meshes = {
        r["id"]: args.data_root / "ycb" / r["mesh"] for r in manifest["objects"] if r.get("mesh")
    }
    report = {
        "scope": __doc__,
        "script_sha256": sha256(__file__),
        "mujoco_version": mujoco.__version__,
        "source_report_sha256": sha256(args.run / "report.json"),
        "configuration_sha256": sha256(configuration),
        "cases": [],
    }
    for world in args.worlds:
        variant = bank.variants[int(variants[world])]
        model = cpu_scene(
            bank, variant, float(initial["mass_multiplier"][world]), meshes[variant.object_id]
        )
        body, geom = model.body("object").id, model.geom("object_geom").id
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        vertices = (
            np.asarray(model.mesh_vert[start : start + count], dtype=float)
            @ rotation.reshape(3, 3).T
            + model.geom_pos[geom]
        )
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        normals = np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        )
        backwards = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
        faces[backwards] = faces[backwards][:, [0, 2, 1]]
        selected = np.unique(faces)
        inverse = np.full(len(vertices), -1, dtype=int)
        inverse[selected] = np.arange(len(selected))
        filename = args.output / f"world{world}.npz"
        np.savez_compressed(
            filename,
            vertices=vertices[selected],
            faces=inverse[faces],
            initial_qpos=np.asarray(trace[0, world, :7]),
            initial_qvel=np.asarray(trace[0, world, 7:]),
            mass=model.body_mass[body],
            inertia=model.body_inertia[body],
            inertial_pos=model.body_ipos[body],
            inertial_quat=model.body_iquat[body],
            object_friction=model.geom_friction[geom],
            table_friction=model.geom_friction[model.geom("table").id],
            table_position=model.geom_pos[model.geom("table").id],
            table_halfsize=model.geom_size[model.geom("table").id],
            gravity=model.opt.gravity,
        )
        report["cases"].append(
            {
                "world": world,
                "object_id": variant.object_id,
                "scale": variant.scale,
                "asset": filename.name,
                "asset_sha256": sha256(filename),
                "source_mesh": str(meshes[variant.object_id]),
                "source_mesh_sha256": sha256(meshes[variant.object_id]),
                "hull_vertices": len(selected),
                "hull_faces": len(faces),
                "mass_kg": float(model.body_mass[body]),
                "initial_qpos": trace[0, world, :7].tolist(),
                "initial_qvel": trace[0, world, 7:].tolist(),
            }
        )
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["cases"], indent=2))


if __name__ == "__main__":
    main()
