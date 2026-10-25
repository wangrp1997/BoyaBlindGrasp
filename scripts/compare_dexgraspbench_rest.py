"""Measure native DexGraspBench object support without robot contact.

Execute the fixed upstream MjHO class, overriding only _add_hand to omit the
robot. AST loading avoids importing unused visualization/retargeting packages;
the constructor, object loader, friction, reset and external-force methods are
unchanged. This is an isolated support diagnostic, not a benchmark evaluation.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

COMMIT = "d9ea6cf282de1f463c20fa54b4f68d7025bad40e"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def upstream_class(source):
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MjHO")
    module = ast.Module(body=[cls], type_ignores=[])
    namespace = {"__file__": str(source), "os": os, "np": np, "mujoco": mujoco}
    exec(compile(module, str(source), "exec"), namespace)

    class ObjectOnly(namespace["MjHO"]):
        def _add_hand(self, xml_path, mocap_base):
            pass

    return ObjectOnly


def excursion(qpos):
    position = float(np.linalg.norm(qpos[:, :3] - qpos[0, :3], axis=-1).max())
    cosine = np.clip(np.abs(qpos[:, 3:7] @ qpos[0, 3:7]), 0, 1)
    return {"translation_mm": position * 1000,
            "rotation_deg": float(np.rad2deg(2 * np.arccos(cosine)).max())}


def simulate(scene, pose, mode, seconds, output):
    scene.reset_pose_qpos(np.empty(0), pose)
    if mode == "tabletop_weight":
        scene.set_ext_force_on_obj(np.array([0, 0, -1.0, 0, 0, 0]))
    elif mode not in ("loaded_no_force", "tabletop_no_force"):
        raise ValueError(mode)
    model, data = scene.model, scene.data
    dt = float(model.opt.timestep)
    steps = round(seconds / dt)
    state = np.empty((steps + 1, 13))
    state[0] = np.r_[data.qpos, data.qvel]
    initial_support = data.qfrc_constraint.copy()
    initial_contact_count = int(data.ncon)
    vertices = []
    for geom in range(model.ngeom):
        if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertex = model.mesh_vert[start:start + count]
        vertices.append(vertex @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    initial_bottom = float(np.concatenate(vertices)[:, 2].min())
    support = np.empty((steps, 6))
    contact_count = np.empty(steps, dtype=int)
    contact_min = np.full(steps, np.nan)
    consecutive = longest = 0
    accepted_at = None
    for step in range(steps):
        mujoco.mj_step(model, data)
        state[step + 1] = np.r_[data.qpos, data.qvel]
        support[step] = data.qfrc_constraint
        contact_count[step] = data.ncon
        if data.ncon:
            contact_min[step] = min(contact.dist for contact in data.contact)
        linear = np.linalg.norm(data.qvel[:3])
        angular = np.linalg.norm(data.qvel[3:])
        consecutive = consecutive + 1 if linear <= 0.002 and angular <= 0.02 else 0
        longest = max(longest, consecutive)
        if accepted_at is None and consecutive * dt >= 0.2 and (step + 1) * dt <= 5:
            accepted_at = (step + 1) * dt
    tail_start = max(0, steps - round(1 / dt))
    tail = state[tail_start:]
    result = {
        "mode": mode, "seconds": seconds, "physics_dt": dt,
        "gravity_disabled": bool(int(model.opt.disableflags)
                                 & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)),
        "external_force_N_Nm": data.xfrc_applied[-1].tolist(),
        "initial_pose": pose.tolist(), "initial_velocity": state[0, 7:].tolist(),
        "initial_lowest_vertex_z_m": initial_bottom,
        "initial_contact_count": initial_contact_count,
        "initial_constraint_force_N_Nm": initial_support.tolist(),
        "from_initial": excursion(state), "last_one_second": excursion(tail),
        "last_second_max_linear_mm_s": float(np.linalg.norm(tail[:, 7:10], axis=-1).max() * 1000),
        "last_second_max_angular_rad_s": float(np.linalg.norm(tail[:, 10:], axis=-1).max()),
        "final_linear_mm_s": float(np.linalg.norm(data.qvel[:3]) * 1000),
        "final_angular_rad_s": float(np.linalg.norm(data.qvel[3:])),
        "first_velocity_hold_within_5s": accepted_at,
        "longest_velocity_hold_seconds": longest * dt,
        "last_second_steps_without_contacts": int((contact_count[tail_start:] == 0).sum()),
        "last_second_contact_count_range": [int(contact_count[tail_start:].min()),
                                            int(contact_count[tail_start:].max())],
        "last_second_support_force_z_range_N": [float(support[tail_start:, 2].min()),
                                                 float(support[tail_start:, 2].max())],
        "last_second_mean_support_force_z_N": float(support[tail_start:, 2].mean()),
        "min_contact_distance_m": float(np.nanmin(contact_min))
        if np.isfinite(contact_min).any() else None,
    }
    np.savez_compressed(output, state=state, support_force=support,
                        contact_count=contact_count, min_contact_distance=contact_min)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("downloads/dexgraspbench_rest_20261024"))
    parser.add_argument("--source", type=Path, default=Path(
        "downloads/reset_references_2026-10-23/JYChen18__DexGraspBench/src/util/hand_util.py"))
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds < 5 or not np.isfinite(args.seconds):
        parser.error("Run for at least five seconds")
    args.output.mkdir(parents=True, exist_ok=False)
    cls = upstream_class(args.source.resolve())
    assets = args.root / "assets/DGN_2k/processed_data"
    samples = sorted((args.root / "source/output").rglob("0.npy"))
    if len(samples) != 5:
        raise ValueError(f"Expected five official examples, got {len(samples)}")
    report = {
        "repository": "JYChen18/DexGraspBench", "commit": COMMIT,
        "mujoco_version": mujoco.__version__, "numpy_version": np.__version__,
        "upstream_source": str(args.source), "upstream_source_sha256": sha256(args.source),
        "script_sha256": sha256(__file__),
        "scope": "Object-only CPU support diagnostic; robot omitted; not full evaluation",
        "initialization": {
            "fc": "Official scale010_pose000/0.npy poses, no floor, matching setting=fc",
            "tabletop": "All official info/tabletop_pose.json poses; translation scaled by 0.1",
        },
        "velocity_hold": {"linear_m_s": 0.002, "angular_rad_s": 0.02,
                          "hold_seconds": 0.2, "deadline_seconds": 5.0,
                          "note": "Diagnostic velocity comparison, not native DGB acceptance"},
        "cases": [],
    }
    for sample in samples:
        grasp = np.load(sample, allow_pickle=True).item()
        object_id = sample.parent.parent.name
        obj_path = assets / object_id
        info_path = obj_path / "info/simplified.json"
        info = json.loads(info_path.read_text())
        coef = info["mass"] / (info["density"] * info["scale"] ** 3)
        density = 0.1 / (coef * grasp["obj_scale"] ** 3)
        kwargs = dict(obj_path=str(obj_path.resolve()), obj_scale=grasp["obj_scale"],
                      obj_density=density, hand_xml_path=None, hand_mocap=False,
                      exclude_table_contact=None, friction_coef=[0.6, 0.02])
        scene = cls(**kwargs, has_floor_z0=False)
        body = scene.model.body("object").id
        metadata = {
            "object_id": object_id, "scale": float(grasp["obj_scale"]),
            "sample": str(sample), "sample_sha256": sha256(sample),
            "info_sha256": sha256(info_path), "mass_kg": float(scene.model.body_mass[body]),
            "convex_pieces": len(list((obj_path / "urdf/meshes").glob("*.obj"))),
            "mesh_sha256": {
                p.name: sha256(p) for p in sorted((obj_path / "urdf/meshes").glob("*.obj"))},
            "geom_condim": scene.model.geom_condim.tolist(),
            "geom_friction": scene.model.geom_friction.tolist(),
            "noslip_iterations": int(scene.model.opt.noslip_iterations),
            "impratio": float(scene.model.opt.impratio),
        }
        result = simulate(scene, np.asarray(grasp["obj_pose"]), "loaded_no_force", args.seconds,
                          args.output / f"{object_id}_loaded_no_force.npz")
        report["cases"].append(metadata | {"pose_index": None, "floor": False} | result)
        scene = cls(**kwargs, has_floor_z0=True)
        poses_path = obj_path / "info/tabletop_pose.json"
        poses = np.array(json.loads(poses_path.read_text()))
        poses[:, :3] *= grasp["obj_scale"]
        for index, pose in enumerate(poses):
            for mode in ("tabletop_no_force", "tabletop_weight"):
                result = simulate(scene, pose, mode, args.seconds,
                                  args.output / f"{object_id}_pose{index:03}_{mode}.npz")
                report["cases"].append(metadata | {"pose_index": index, "floor": True,
                                                   "poses_sha256": sha256(poses_path)} | result)
        print(json.dumps({"object": object_id, "tabletop_poses": len(poses),
                          "convex_pieces": metadata["convex_pieces"]}), flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
