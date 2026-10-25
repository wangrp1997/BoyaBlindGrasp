"""Run this project's recorded object hulls in CanonDex's native arm scene.

Run with the existing Isaac interpreter. Only this project's output directory
is written; CanonDex modules and shared dependencies are imported read-only.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def measure(states, dt):
    import numpy as np

    tail = states[-round(1 / dt) - 1 :]
    quat = tail[:, 3:7].copy()
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    angles = 2 * np.arccos(np.clip(np.abs(quat @ quat[0]), 0, 1))
    quiet = (np.linalg.norm(states[1:, 7:10], axis=1) <= 0.002) & (
        np.linalg.norm(states[1:, 10:13], axis=1) <= 0.02
    )
    longest = consecutive = 0
    for value in quiet:
        consecutive = consecutive + 1 if value else 0
        longest = max(longest, consecutive)
    return {
        "last_second_position_excursion_mm": float(
            np.linalg.norm(tail[:, :3] - tail[0, :3], axis=1).max() * 1000
        ),
        "last_second_rotation_excursion_deg": float(np.rad2deg(angles).max()),
        "last_second_maximum_linear_mm_s": float(
            np.linalg.norm(tail[:, 7:10], axis=1).max() * 1000
        ),
        "last_second_maximum_angular_rad_s": float(np.linalg.norm(tail[:, 10:13], axis=1).max()),
        "longest_original_velocity_hold_seconds": longest * dt,
        "meets_original_velocity_window": bool(longest * dt >= 0.2),
        "last_second_all_velocity_samples_quiet": bool(
            (np.linalg.norm(tail[:, 7:10], axis=1) <= 0.002).all()
            and (np.linalg.norm(tail[:, 10:13], axis=1) <= 0.02).all()
        ),
    }


def run(args):
    import importlib.metadata

    import canondex.paths as paths
    import numpy as np
    import torch
    import trimesh
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation

    paths.HAND_URDF = args.hand_urdf
    paths.HAND_SCENE = args.hand_scene
    paths.UR_REFERENCE = args.adapter / "reference"
    os.environ["CANONDEX_UR_DESCRIPTION"] = str(args.adapter / "ur_description")

    import isaaclab.sim as sim_utils
    from canondex.grasp.convex_partition import split_convex
    from canondex.grasp.physics import GraspPhysicsConfig
    from canondex.robots.reference import load_reference
    from canondex.scene.convex_cooking import author_convex
    from canondex.scene.execute_motion import enable_robot_contacts
    from canondex.scene.grasp_object import configure_contact_materials
    from canondex.scene.runtime import create_scene, forward_scene
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from template_gripper_native_audit import audit_scene

    started = time.perf_counter()
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    cases = []
    for row in manifest["cases"]:
        source = args.inputs / row["asset"]
        if digest(source) != row["asset_sha256"]:
            raise ValueError("Input asset hash differs: " + str(source))
        with np.load(source) as data:
            payload = {key: data[key].copy() for key in data.files}
        cases.append(dict(row, **payload))
    box = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
    shared = (
        {
            key: cases[0][key]
            for key in (
                "object_friction",
                "table_friction",
                "table_position",
                "table_halfsize",
                "gravity",
            )
        }
        if args.matched
        else {}
    )
    cases.append(
        dict(
            world="box_control",
            object_id="procedural_box",
            scale=1.0,
            vertices=np.asarray(box.vertices),
            faces=np.asarray(box.faces),
            mass=np.array(0.1),
            inertia=np.full(3, 0.1 * 0.05**2 / 6),
            inertial_pos=np.zeros(3),
            inertial_quat=np.array([1.0, 0, 0, 0]),
            initial_qpos=np.array([0.25, 0.15, 0.625, 1.0, 0, 0, 0]),
            initial_qvel=np.zeros(6),
            **shared,
        )
    )
    profile = GraspPhysicsConfig(
        collision_coordinate_scale=args.collision_coordinate_scale,
        collision_vertex_limit=args.collision_vertex_limit,
        recenter_collision=args.representation == "tetrahedra",
    )
    bodies, partitions = {}, {}
    translation = np.array([2.0, 0.0, -0.6])

    def setup(sim, robot):
        if args.matched:
            UsdGeom.Xformable(sim.stage.GetPrimAtPath("/World/ground")).AddTranslateOp(
                opSuffix="source_floor"
            ).Set(Gf.Vec3d(0, 0, float(translation[2])))
            UsdGeom.Xform.Define(sim.stage, "/World/ComparisonTables")
            for index, case in enumerate(cases):
                offset = translation + np.array([2.0 * index, 0, 0])
                table_material = sim_utils.RigidBodyMaterialCfg(
                    static_friction=float(case["table_friction"][0]),
                    dynamic_friction=float(case["table_friction"][0]),
                    restitution=0.0,
                    friction_combine_mode="max",
                )
                table_cfg = sim_utils.CuboidCfg(
                    size=tuple(2 * case["table_halfsize"]),
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        collision_enabled=True,
                        contact_offset=0.001,
                        rest_offset=0.0,
                    ),
                    physics_material=table_material,
                )
                table_cfg.func(
                    f"/World/ComparisonTables/table{index}",
                    table_cfg,
                    translation=tuple(case["table_position"] + offset),
                )
            material_path = "/World/ComparisonFloorMaterial"
            table_material.func(material_path, table_material)
            sim_utils.bind_physics_material("/World/ground", material_path)
        UsdGeom.Xform.Define(sim.stage, "/World/SupportObjects")
        for index, case in enumerate(cases):
            name = str(case["world"])
            root = "/World/SupportObjects/world" + name
            body = UsdGeom.Xform.Define(sim.stage, root)
            parking = (8.0 + 2.0 * index, 0.0, 1.0)
            body.AddTranslateOp().Set(Gf.Vec3d(*parking))
            rigid = dict(
                disable_gravity=True,
                kinematic_enabled=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=2.0,
            )
            if args.sleep == "disabled":
                rigid["sleep_threshold"] = 0.0
            sim_utils.define_rigid_body_properties(root, sim_utils.RigidBodyPropertiesCfg(**rigid))
            sim_utils.define_mass_properties(
                root, sim_utils.MassPropertiesCfg(mass=float(case["mass"]))
            )
            mass_api = UsdPhysics.MassAPI(body.GetPrim())
            mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, case["inertial_pos"])))
            mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, case["inertia"])))
            q = case["inertial_quat"]
            mass_api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
            mesh = trimesh.Trimesh(vertices=case["vertices"], faces=case["faces"], process=False)
            if args.representation == "tetrahedra":
                # An interior-point fan partitions a convex solid exactly.
                # Each native hull has four vertices, avoiding hull simplification.
                parts = []
                for face in mesh.faces:
                    points = np.vstack([mesh.center_mass, mesh.vertices[face]])
                    faces = np.array([[1, 2, 3], [0, 2, 1], [0, 3, 2], [0, 1, 3]])
                    normals = np.cross(
                        points[faces[:, 1]] - points[faces[:, 0]],
                        points[faces[:, 2]] - points[faces[:, 0]],
                    )
                    reverse = (
                        np.einsum("ij,ij->i", normals, points[faces].mean(1) - points.mean(0)) < 0
                    )
                    faces[reverse] = faces[reverse][:, [0, 2, 1]]
                    part = trimesh.Trimesh(vertices=points, faces=faces, process=False)
                    if part.volume <= 0:
                        raise ValueError("Nonpositive source tetrahedron volume")
                    parts.append(part)
                np.testing.assert_allclose(
                    sum(p.volume for p in parts), mesh.volume, rtol=1e-9, atol=1e-15
                )
            else:
                parts = split_convex(
                    mesh,
                    vertex_limit=profile.collision_vertex_limit,
                    max_extent=profile.collision_max_extent_m,
                )
            partitions[name] = dict(
                source_vertices=len(mesh.vertices),
                parts=len(parts),
                source_volume_m3=float(mesh.volume),
                partition_volume_m3=float(sum(p.volume for p in parts)),
            )
            for number, part in enumerate(parts):
                geom = author_convex(sim.stage, root + f"/collision_{number:03}", part, profile)
                sim_utils.define_collision_properties(
                    str(geom.GetPath()),
                    sim_utils.CollisionPropertiesCfg(rest_offset=0.0, contact_offset=0.001),
                )
            material = sim_utils.RigidBodyMaterialCfg(
                static_friction=float(case["object_friction"][0]) if args.matched else 0.6,
                dynamic_friction=float(case["object_friction"][0]) if args.matched else 0.6,
                restitution=0.0,
                friction_combine_mode="max" if args.matched else "average",
            )
            mat_path = root + "/Material"
            material.func(mat_path, material)
            sim_utils.bind_physics_material(root, mat_path)
            PhysxSchema.PhysxContactReportAPI.Apply(body.GetPrim()).CreateThresholdAttr(0.0)
            bodies[name] = RigidObject(
                RigidObjectCfg(
                    prim_path=root,
                    spawn=None,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(8.0 + 2.0 * index, 0.0, 1.0)),
                )
            )
        enable_robot_contacts(sim)

    sim, robot, urdf, _ = create_scene(
        args.output,
        load_reference(),
        args.device,
        self_collisions=True,
        before_reset=setup,
        physics_profile=profile,
        timestep=args.timestep,
    )
    dt = float(sim.get_physics_dt())
    for body in bodies.values():
        body.update(dt)
        np.testing.assert_allclose(
            body.data.root_link_pose_w.torch[0, :3].cpu().numpy(),
            body.data.default_root_pose[0, :3].cpu().numpy(),
            atol=1e-6,
            rtol=0,
        )
    robot_paths = [
        str(p.GetPath())
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/Robot"))
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    floor_roots = ["/World/ground"] + (["/World/ComparisonTables"] if args.matched else [])
    floor_paths = [
        str(p.GetPath())
        for root in floor_roots
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath(root))
        if p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]
    if not robot_paths or not floor_paths:
        raise RuntimeError("Full arm robot or native floor is missing")
    native_geometry = audit_scene(
        sim, args.output, ["object"], roots=tuple(b.cfg.prim_path for b in bodies.values())
    )
    if args.require_exact_geometry and not native_geometry["within_20um"]:
        raise RuntimeError("Native cooked geometry changed by more than 20 micrometers")
    native = {}
    views = {}
    for case in cases:
        name = str(case["world"])
        body = bodies[name]
        material = (
            {
                "object_sliding_friction": float(case["object_friction"][0]),
                "table_sliding_friction": float(case["table_friction"][0]),
                "combine_mode": "max",
                "scope": "authored from source values",
            }
            if args.matched
            else configure_contact_materials(robot, body, 0.6)
        )
        values = {
            "materials": material,
            "mass_kg": body.root_view.get_masses().numpy().tolist(),
            "inertias": body.root_view.get_inertias().numpy().tolist(),
            "coms": body.root_view.get_coms().numpy().tolist(),
        }
        if hasattr(body.root_view, "get_sleep_thresholds"):
            values["sleep_thresholds"] = body.root_view.get_sleep_thresholds().numpy().tolist()
        prim = sim.stage.GetPrimAtPath(body.cfg.prim_path)
        values["usd_sleep_and_kinematic_attributes"] = {
            attribute.GetName(): attribute.Get()
            for attribute in prim.GetAttributes()
            if any(
                word in attribute.GetName().lower()
                for word in ("sleep", "stabilization", "kinematic")
            )
        }
        values["usd_applied_schemas"] = prim.GetAppliedSchemas()
        np.testing.assert_allclose(
            np.asarray(values["mass_kg"]).ravel(), float(case["mass"]), rtol=2e-5
        )
        eigenvalues = np.linalg.eigvalsh(np.asarray(values["inertias"]).reshape(-1, 3, 3)[0])
        np.testing.assert_allclose(
            np.sort(eigenvalues), np.sort(case["inertia"]), rtol=2e-4, atol=1e-10
        )
        com = np.asarray(values["coms"]).reshape(-1, 7)[0]
        np.testing.assert_allclose(com[:3], case["inertial_pos"], atol=1e-6)
        expected_q = case["inertial_quat"][[1, 2, 3, 0]]
        if abs(float(com[3:] @ expected_q)) < 1 - 2e-5:
            raise RuntimeError("Native inertia frame differs from the exported object")
        native[name] = values
        views[name] = sim.physics_sim_view.create_rigid_contact_view(
            [body.cfg.prim_path],
            filter_patterns=[floor_paths + robot_paths],
            max_contact_data_count=4096,
        )
    report = dict(
        complete=False,
        scope=__doc__,
        cases=[],
        partitions=partitions,
        input_manifest_sha256=digest(args.inputs / "manifest.json"),
        script_sha256=digest(__file__),
        device=args.device,
        sleep=args.sleep,
        representation=args.representation,
        floor_contact_view_targets=floor_paths,
        native_body_properties=native,
        physics_dt_s=dt,
        physics_profile=profile.to_dict(),
        physics_steps=0,
        gravity=[0.0, 0.0, 0.0],
        downward_acceleration_equivalent_m_s2=10.0,
        uniform_position_translation_m=translation.tolist(),
        translation_reason="Align z=.6 tabletop to native z=0 plane; separate all trials from arm",
        robot_present=True,
        robot_bodies=len(robot_paths),
        robot_urdf_sha256=digest(urdf),
        robot_native_physics=sim.canondex_robot_physics,
        native_geometry_audit_sha256=digest(args.output / "native_audit.json"),
        native_geometry_within_20um=native_geometry["within_20um"],
        versions={
            n: importlib.metadata.version(n)
            for n in ["isaacsim", "isaaclab", "torch", "numpy", "warp-lang"]
        },
        source_sha256={str(p): digest(p) for p in (args.canon_root / "canondex").rglob("*.py")},
    )
    write_json(args.output / "report.json", report)

    if args.matched:
        from isaac_rest_batch import run_batched

        return run_batched(
            args,
            sim,
            robot,
            cases,
            bodies,
            views,
            translation,
            report,
            started,
            measure,
            digest,
            write_json,
        )

    def state(body):
        pose = body.data.root_link_pose_w.torch[0].detach().cpu().numpy().copy()
        velocity = body.data.root_link_vel_w.torch[0].detach().cpu().numpy().copy()
        # Lab 3 poses are XYZW; output uses the original MuJoCo XYZ/WXYZ format.
        return np.r_[pose[:3], pose[6], pose[3:6], velocity]

    def advance():
        robot.write_data_to_sim()
        for item in bodies.values():
            item.write_data_to_sim()
        sim.step(render=False)
        report["physics_steps"] += 1
        robot.update(dt)
        for item in bodies.values():
            item.update(dt)

    previous = None
    for case in cases:
        name = str(case["world"])
        body = bodies[name]
        if previous is not None:
            previous.permanent_wrench_composer.reset()
            previous.write_root_link_pose_to_sim_index(root_pose=previous.data.default_root_pose)
            previous.write_root_link_velocity_to_sim_index(
                root_velocity=previous.data.default_root_vel
            )
        body.reset()
        pose = case["initial_qpos"].copy()
        pose[:3] += translation
        pose_xyzw = pose[[0, 1, 2, 4, 5, 6, 3]]
        velocity = case["initial_qvel"].copy()
        velocity[3:] = Rotation.from_quat(pose_xyzw[3:]).apply(velocity[3:])
        body.write_root_link_pose_to_sim_index(
            root_pose=torch.tensor(pose_xyzw[None], dtype=torch.float32, device=body.device)
        )
        body.write_root_link_velocity_to_sim_index(
            root_velocity=torch.tensor(velocity[None], dtype=torch.float32, device=body.device)
        )
        body.permanent_wrench_composer.reset()
        force = torch.tensor([[[0.0, 0.0, -10 * float(case["mass"])]]], device=body.device)
        body.permanent_wrench_composer.add_forces_and_torques_index(forces=force, is_global=True)
        # Calibrate actual acceleration away from every support/contact. This
        # does not rely on a contact-force reporting API to validate gravity.
        airborne = pose_xyzw.copy()
        airborne[2] += 10.0
        body.write_root_link_pose_to_sim_index(
            root_pose=torch.tensor(airborne[None], dtype=torch.float32, device=body.device)
        )
        body.write_root_link_velocity_to_sim_index(
            root_velocity=torch.tensor(velocity[None], dtype=torch.float32, device=body.device)
        )
        forward_scene(sim)
        body.update(dt)
        calibration = []
        for step in range(round(0.1 / dt)):
            advance()
            current = state(body)
            calibration.append(current)
            matrix = views[name].get_contact_force_matrix(dt=dt).numpy()
            if np.max(np.abs(matrix)) > 1e-5:
                raise RuntimeError("Contact during the freefall force calibration")
        calibration = np.asarray(calibration)
        expected_vz = -10.0 * dt * np.arange(1, len(calibration) + 1)
        np.testing.assert_allclose(calibration[:, 9], expected_vz, atol=2e-5, rtol=0)
        np.testing.assert_allclose(calibration[:, 7:9], 0.0, atol=2e-5, rtol=0)
        np.savez_compressed(args.output / f"world{name}_freefall.npz", states=calibration)
        freefall = dict(
            steps=len(calibration),
            measured_downward_acceleration_m_s2=float(-calibration[-1, 9] / (0.1)),
            maximum_vertical_velocity_error_m_s=float(
                np.max(np.abs(calibration[:, 9] - expected_vz))
            ),
            contacts=False,
        )
        # Start the tabletop measurement once at the original zero velocity.
        body.write_root_link_pose_to_sim_index(
            root_pose=torch.tensor(pose_xyzw[None], dtype=torch.float32, device=body.device)
        )
        body.write_root_link_velocity_to_sim_index(
            root_velocity=torch.tensor(velocity[None], dtype=torch.float32, device=body.device)
        )
        forward_scene(sim)
        body.update(dt)
        steps = round(args.seconds / dt)
        states = np.empty((steps + 1, 13))
        states[0] = state(body)
        np.testing.assert_allclose(states[0, :3], pose[:3], atol=5e-7, rtol=0)
        np.testing.assert_allclose(states[0, 7:], velocity, atol=1e-8, rtol=0)
        if abs(float(states[0, 3:7] @ pose[3:7])) < 1 - 2e-6:
            raise RuntimeError("Initial object rotation was not preserved")
        contacts = np.zeros((steps, 2), dtype=int)
        forces_z = np.zeros(steps)
        raw_point_force_sum_z = np.zeros(steps)
        duplicate_floor_references = np.zeros(steps, dtype=int)
        for step in range(steps):
            advance()
            states[step + 1] = state(body)
            forces, _, normals, _, counts, starts = [
                a.numpy() for a in views[name].get_contact_data(dt=dt)
            ]
            if int(counts.sum()) >= 4096:
                raise RuntimeError("Contact buffer is full")
            contacts[step] = [
                counts[:, : len(floor_paths)].sum(),
                counts[:, len(floor_paths) :].sum(),
            ]
            # Parent/child static target patterns can reference the same rows.
            # Sum each referenced contact row once; retain alias counts as evidence.
            floor_indices = set()
            for column in range(len(floor_paths)):
                first, count = int(starts[0, column]), int(counts[0, column])
                floor_indices.update(range(first, first + count))
            indices = np.asarray(sorted(floor_indices), dtype=int)
            duplicate_floor_references[step] = int(contacts[step, 0]) - len(indices)
            if len(indices):
                raw_point_force_sum_z[step] = float(
                    np.sum(forces[indices].reshape(-1) * normals[indices, 2])
                )
            matrix = views[name].get_contact_force_matrix(dt=dt).numpy()
            if matrix.shape != (1, len(floor_paths) + len(robot_paths), 3):
                raise RuntimeError("Unexpected native force-matrix shape")
            forces_z[step] = float(matrix[0, : len(floor_paths), 2].sum())
            if contacts[step, 1]:
                raise RuntimeError("Robot contacted the measured object")
        if not np.isfinite(states).all() or not np.isfinite(forces_z).all():
            raise RuntimeError("Nonfinite object trajectory or support force")
        filename = args.output / f"world{name}.npz"
        np.savez_compressed(
            filename,
            states=states,
            contacts=contacts,
            support_force_z_N=forces_z,
            raw_point_force_sum_z_N=raw_point_force_sum_z,
            duplicate_floor_references=duplicate_floor_references,
        )
        tail = round(1 / dt)
        row = dict(
            world=case["world"],
            object_id=case["object_id"],
            scale=float(case["scale"]),
            mass_kg=float(case["mass"]),
            freefall_calibration=freefall,
            physics_steps=steps,
            object_state_writes_during_measurement=0,
            robot_contact_samples=int(contacts[:, 1].sum()),
            duplicate_floor_contact_references=int(duplicate_floor_references.sum()),
            last_second_steps_without_floor_contacts=int((contacts[-tail:, 0] == 0).sum()),
            last_second_mean_signed_floor_force_z_N=float(forces_z[-tail:].mean()),
            last_second_mean_raw_point_force_sum_z_N=float(raw_point_force_sum_z[-tail:].mean()),
            support_force_source="native get_contact_force_matrix, floor columns",
            force_sign_scope="Raw native normal direction; compare magnitude with applied weight",
            trajectory=filename.name,
            trajectory_sha256=digest(filename),
            **measure(states, dt),
        )
        report["cases"].append(row)
        write_json(args.output / "report.json", report)
        print("CANONDEX_SUPPORT " + json.dumps(row), flush=True)
        previous = body
    report.update(complete=True, wall_s=time.perf_counter() - started)
    write_json(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canon-root", type=Path, default=Path("/home/wangrenpeng/CanonDex"))
    parser.add_argument(
        "--hand-urdf",
        type=Path,
        default=Path("/home/wangrenpeng/tendon-spin/assets/hand/boya.urdf"),
    )
    parser.add_argument(
        "--hand-scene",
        type=Path,
        default=Path("/home/wangrenpeng/tendon-spin/assets/grasp/scene.xml"),
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--sleep", choices=["native", "disabled"], default="native")
    parser.add_argument("--collision-coordinate-scale", type=float, default=1.0)
    parser.add_argument("--collision-vertex-limit", type=int, default=128)
    parser.add_argument("--require-exact-geometry", action="store_true")
    parser.add_argument(
        "--representation", choices=["native_partition", "tetrahedra"], default="native_partition"
    )
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Batch all cases with source box, gravity and sliding friction",
    )
    parser.add_argument("--timestep", type=float)
    args = parser.parse_args()
    for name in ["adapter", "inputs", "output", "canon_root", "hand_urdf", "hand_scene"]:
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "script_at_run.py").write_bytes(Path(__file__).read_bytes())
    if args.matched:
        for source, target in (
            (Path(__file__).with_name("isaac_rest_batch.py"), "batch_at_run.py"),
            (
                Path(__file__).resolve().parents[1] / "src/boya_blind_grasp/settling.py",
                "settling_at_run.py",
            ),
            (
                Path(__file__).resolve().parents[1] / "configs/reproduction.toml",
                "config_at_run.toml",
            ),
        ):
            (args.output / target).write_bytes(source.read_bytes())
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.canon_root))
    sys.path.insert(0, str(args.canon_root / "scripts/research"))
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=args.device)
    exit_code = 0
    try:
        run(args)
    except BaseException as exc:
        exit_code = 1
        write_json(args.output / "failure.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    finally:
        launcher.app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
