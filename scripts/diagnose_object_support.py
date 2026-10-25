"""Isolate recorded object support contacts without changing the task defaults."""

import argparse
import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root


@wp.func
def best_aligned_faces(vert1: wp.array[wp.vec3], len1: int,
                       vert2: wp.array[wp.vec3], len2: int) -> tuple[int, wp.vec2i]:
    """Diagnostic counterpart of MuJoCo 3.16 alignedFaces: search all candidates."""
    result = wp.vec2i()
    found = int(0)
    best = float(-wp.static(math.cos(0.0889)))
    for i in range(len1):
        for j in range(len2):
            value = wp.dot(vert1[i], vert2[j])
            if value < best:
                best = value
                result = wp.vec2i(i, j)
                found = 1
    return found, result


def numbers(value):
    return " ".join(str(float(x)) for x in np.atleast_1d(value))


def scene(mesh, inertia, multiplier, plane):
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    robot = ET.parse(repository_root() / "assets/robot.xml").getroot()
    root.append(copy.deepcopy(robot.find("option")))
    root.append(copy.deepcopy(robot.find("default")))
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="mesh", file=str(mesh),
                  scale=numbers([inertia["scale"]] * 3))
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name="object")
    ET.SubElement(body, "freejoint")
    geom = ET.SubElement(body, "geom", name="object_geom", type="mesh", mesh="mesh",
                         mass=str(inertia["mass_kg"]))
    legacy = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    geom.set("pos", numbers(-legacy.body_ipos[1]))
    geom.set("contype", "1")
    assets.find("mesh").set("inertia", "convex")
    ET.SubElement(body, "inertial", pos=numbers(inertia["center_of_mass_m"]),
                  quat=numbers(inertia["inertial_quaternion"]),
                  mass=str(inertia["mass_kg"] * multiplier),
                  diaginertia=numbers(np.array(inertia["inertia_principal_kg_m2"]) * multiplier))
    table = ET.parse(repository_root() / "assets/scene.xml").find("worldbody/geom[@name='table']")
    table = copy.deepcopy(table)
    table.attrib.pop("material")
    if plane:
        table.set("type", "plane")
        table.set("pos", "-0.1 0.15 0.6")
        table.set("size", "0.7 0.7 0.1")
    world.insert(0, table)
    return root


def summarize(states, contacts, force, acceleration, iterations, dt):
    positions = states[:, :3]
    distances = contacts[..., 0]
    valid = contacts[..., 4] > 0
    normals_xy = np.linalg.norm(contacts[..., 1:3], axis=-1)
    result = {
        "position_excursion_mm": float(np.linalg.norm(positions - positions[0], axis=-1).max()
                                       * 1000),
        "final_velocity": states[-1, 7:].tolist(),
        "contact_count_range": [int(valid.sum(-1).min()), int(valid.sum(-1).max())],
        "steps_without_contacts": int((valid.sum(-1) == 0).sum()),
        "contact_normal_horizontal_max": float(normals_xy[valid].max(initial=0)),
        "contact_normal_horizontal_p95": float(np.percentile(normals_xy[valid], 95))
        if valid.any() else None,
        "contact_distance_range_m": [float(distances[valid].min()),
                                     float(distances[valid].max())] if valid.any() else None,
        "mean_support_force_N": force[:, :3].mean(0).tolist(),
        "support_force_z_range_N": [float(force[:, 2].min()), float(force[:, 2].max())],
        "max_acceleration": np.abs(acceleration).max(0).tolist(),
        "solver_iterations_range": [int(iterations.min()), int(iterations.max())],
        "duration_seconds": (len(states) - 1) * dt,
    }
    return result


def run_cpu(model, initial, steps):
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = initial[:7], initial[7:]
    states = np.empty((steps + 1, 13))
    states[0] = initial
    contacts = np.zeros((steps, 32, 5))
    force, acceleration = np.empty((steps, 6)), np.empty((steps, 6))
    iterations = np.empty(steps, dtype=int)
    for step in range(steps):
        mujoco.mj_step(model, data)
        states[step + 1] = np.r_[data.qpos, data.qvel]
        for i, contact in enumerate(data.contact):
            contacts[step, i] = np.r_[contact.dist, contact.frame[:3], 1]
        force[step], acceleration[step] = data.qfrc_constraint, data.qacc
        iterations[step] = data.solver_niter[0]
    return states, contacts, force, acceleration, iterations


def run_warp(model, initial, steps):
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = initial[:7], initial[7:]
    m = mw.put_model(model)
    d = mw.put_data(model, data, nworld=1, nconmax=32, njmax=96)
    qpos, qvel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
    states = torch.empty((steps + 1, 13), device="cuda:0")
    states[0] = torch.tensor(initial, device="cuda:0")
    contacts = torch.zeros((steps, 32, 5), device="cuda:0")
    force, acceleration = torch.empty((steps, 6), device="cuda:0"), torch.empty(
        (steps, 6), device="cuda:0"
    )
    iterations = torch.empty(steps, dtype=torch.int32, device="cuda:0")
    ids = torch.arange(32, device="cuda:0")
    for step in range(steps):
        mw.step(m, d)
        states[step + 1, :7], states[step + 1, 7:] = qpos[0], qvel[0]
        contacts[step, :, 0] = wp.to_torch(d.contact.dist)
        contacts[step, :, 1:4] = wp.to_torch(d.contact.frame)[:, 0]
        contacts[step, :, 4] = ids < wp.to_torch(d.nacon)[0]
        force[step] = wp.to_torch(d.qfrc_constraint)[0]
        acceleration[step] = wp.to_torch(d.qacc)[0]
        iterations[step] = wp.to_torch(d.solver_niter)[0]
    arrays = tuple(value.cpu().numpy() for value in
                   (states, contacts, force, acceleration, iterations))
    assert not d.overflow.numpy().any()
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--motion-run", type=Path,
                        default=Path("runs/initial_object_motion_4096_20261023"))
    parser.add_argument("--inertia-run", type=Path,
                        default=Path("runs/object_inertia_audit_20261023"))
    parser.add_argument("--backend-run", type=Path,
                        default=Path("runs/object_rest_backends_20261023"))
    parser.add_argument("--objects", nargs="+",
                        default=["073-g_lego_duplo", "061_foam_brick", "008_pudding_box"])
    parser.add_argument("--cases", nargs="+", choices=["box", "plane"], default=["box", "plane"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--face-angle-rad", type=float,
                        help="Diagnostic process-only face matching angle; installation unchanged")
    parser.add_argument("--best-aligned-face", action="store_true",
                        help="Diagnostic process-only CPU face selection; original angle retained")
    parser.add_argument("--robust-fallback", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    wp.init()
    wp.set_device("cuda:0")
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    if args.robust_fallback:
        from boya_blind_grasp.warp_collision import install_candidate

        install_candidate(precise_triangle=False, robust_fallback=True)
    if args.face_angle_rad is not None:
        from mujoco_warp._src import collision_gjk

        collision_gjk.FACE_TOL = wp.static(math.cos(args.face_angle_rad))
    if args.best_aligned_face:
        if args.face_angle_rad is not None:
            parser.error("Use one diagnostic override at a time")
        from mujoco_warp._src import collision_gjk

        collision_gjk._aligned_faces = best_aligned_faces
    manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    meshes = {row["id"]: args.data_root.resolve() / "ycb" / row["mesh"]
              for row in manifest["objects"] if row.get("mesh")}
    inertia = json.loads((args.inertia_run / "report.json").read_text())
    rows = json.loads((args.backend_run / "report.json").read_text())["results"]
    motion = np.load(args.motion_run / "object_motion_1ms.npy", mmap_mode="r")
    results = []
    for row in rows:
        if row["object_id"] not in args.objects:
            continue
        physical = next(item for item in inertia["rows"] if
                        (item["object_id"], item["scale"]) == (row["object_id"], row["scale"]))
        initial = np.array(motion[4000, row["world"]], dtype=np.float64)
        for case in args.cases:
            root = scene(
                meshes[row["object_id"]], physical, row["mass_multiplier"], case == "plane"
            )
            label = f"{row['object_id']}_{case}"
            xml = ET.tostring(root, encoding="unicode")
            (args.output / f"{label}.xml").write_text(xml)
            model = mujoco.MjModel.from_xml_string(xml)
            result = {"object_id": row["object_id"], "world": row["world"], "case": case,
                      "weight_N": float(model.body_mass[1] * 9.81), "backends": {}}
            for backend in ("cpu", "cpu_tolerance_1e-6", "warp"):
                model.opt.tolerance = 1e-6 if backend == "cpu_tolerance_1e-6" else 1e-8
                arrays = (run_warp if backend == "warp" else run_cpu)(model, initial, args.steps)
                np.savez_compressed(args.output / f"{label}_{backend}.npz", states=arrays[0],
                                    contacts=arrays[1], force=arrays[2], qacc=arrays[3],
                                    iterations=arrays[4])
                result["backends"][backend] = summarize(*arrays, model.opt.timestep)
                print(json.dumps({"object": row["object_id"], "case": case,
                                  "backend": backend, **result["backends"][backend]}), flush=True)
            results.append(result)
            (args.output / "report.json").write_text(json.dumps({
                "scope": "isolated recorded 4s object states, zero solver warmstart",
                "diagnostic_only": True, "results": results,
                "face_angle_override_rad": args.face_angle_rad,
                "best_aligned_face_override": args.best_aligned_face,
                "robust_fallback_override": args.robust_fallback,
                "script_sha256": sha256(Path(__file__)),
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
