"""Measure original CanonDex objects with its native loader and arm scene.

Invoke with the existing Isaac interpreter. CanonDex and its dependencies remain
read-only; only asset path bindings and evidence are written in this project.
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


def run(args):
    import importlib.metadata

    import canondex.paths as paths
    import numpy as np
    import torch
    from pxr import PhysxSchema, Usd, UsdPhysics

    paths.HAND_URDF = Path("/home/wangrenpeng/tendon-spin/assets/hand/boya.urdf")
    paths.HAND_SCENE = Path("/home/wangrenpeng/tendon-spin/assets/grasp/scene.xml")
    paths.UR_REFERENCE = args.adapter / "reference"
    os.environ["CANONDEX_UR_DESCRIPTION"] = str(args.adapter / "ur_description")

    import canondex.data.assets as asset_paths
    from canondex.grasp.objects import ObjectAsset, load_object
    from canondex.grasp.physics import GraspPhysicsConfig
    from canondex.grasp.settling import SettlingConfig, assess_stability, save_trace
    from canondex.planning.model import PlanningModel
    from canondex.robots.combine_urdf import build
    from canondex.robots.reference import load_reference
    from canondex.scene.execute_motion import enable_robot_contacts
    from canondex.scene.grasp_object import configure_contact_materials, spawn_object
    from canondex.scene.robot_collision import preserve_hand_collision
    from canondex.scene.runtime import create_scene, forward_scene
    from compare_canondex_object_support import measure

    started = time.perf_counter()
    source = args.canon_root / "assets/objects/dgn" / (args.object + ".json")
    original_spec = json.loads(source.read_text())
    bound_spec = dict(original_spec, dataset_root=str(args.dataset_root))
    bound_path = args.output / "bound_object.json"
    write_json(bound_path, bound_spec)
    original_locator = asset_paths.object_spec_path

    def locate(name):
        return bound_path if name == args.object else original_locator(name)

    # Bind only the asset locator. Native load_object performs its unchanged
    # official subset-lock hash validation and geometry/pose validation.
    asset_paths.object_spec_path = locate
    asset = load_object(args.object)
    # Keep the native provenance path while the in-memory spec binds data location.
    asset.path = source
    pose_file = asset.dataset_dir / "info/tabletop_pose.json"
    pose_count = len(json.loads(pose_file.read_text()))
    default_index = asset.spec["tabletop_pose_index"]
    indices = [default_index]
    if args.pose_set == "all":
        indices += [i for i in range(pose_count) if i != default_index]
    reference = load_reference()
    profile = GraspPhysicsConfig()
    expected_model = PlanningModel(build(args.output / "ur16e_boya.urdf", reference=reference))
    objects = {}

    def setup(sim, robot):
        objects["collision_audit"] = preserve_hand_collision(
            sim,
            expected_model,
            rest_offset=profile.hand_rest_offset(0.0015),
            physics_profile=profile,
        )
        objects["object"] = spawn_object(sim, asset, physics_profile=profile)
        enable_robot_contacts(sim)

    sim, robot, urdf, _ = create_scene(
        args.output,
        reference,
        args.device,
        gui=False,
        self_collisions=True,
        before_reset=setup,
        physics_profile=profile,
    )
    obj = objects["object"]
    materials = configure_contact_materials(robot, obj, asset.spec["friction"])
    dt = sim.get_physics_dt()
    obj.update(dt)
    mass = obj.root_view.get_masses().numpy().ravel()
    np.testing.assert_allclose(mass, asset.spec["mass_kg"], rtol=2e-5)
    force = torch.tensor([[[0.0, 0.0, -10 * asset.spec["mass_kg"]]]], device=obj.device)
    obj.permanent_wrench_composer.add_forces_and_torques_index(forces=force, is_global=True)
    robot_paths = [
        str(p.GetPath())
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/Robot"))
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    floor_paths = [
        str(p.GetPath())
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/ground"))
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    if not robot_paths or not floor_paths:
        raise RuntimeError("Native full arm or floor missing")
    contacts = sim.physics_sim_view.create_rigid_contact_view(
        ["/World/Object"], filter_patterns=[floor_paths + robot_paths], max_contact_data_count=4096
    )
    report = dict(
        complete=False,
        object=args.object,
        dataset_object_id=asset.spec["dataset_object_id"],
        source_config=str(source),
        source_config_sha256=digest(source),
        bound_config_sha256=digest(bound_path),
        path_binding_only=True,
        source_spec=original_spec,
        native_asset_manifest=asset.manifest(),
        dataset_pose_count=pose_count,
        default_pose_index=default_index,
        device=args.device,
        sleep="unmodified native default",
        physics_dt_s=dt,
        physics_profile=profile.to_dict(),
        settling_config=SettlingConfig().__dict__,
        native_robot_physics=sim.canondex_robot_physics,
        robot_bodies=len(robot_paths),
        robot_urdf_sha256=digest(urdf),
        native_materials=materials,
        native_mass_kg=mass.tolist(),
        native_sleep_threshold=PhysxSchema.PhysxRigidBodyAPI(
            sim.stage.GetPrimAtPath("/World/Object")
        )
        .GetSleepThresholdAttr()
        .Get(),
        object_dynamic=True,
        object_force_world_N=force.cpu().tolist(),
        object_state_writes_during_measurement=0,
        floor_paths=floor_paths,
        versions={
            n: importlib.metadata.version(n) for n in ["isaacsim", "isaaclab", "torch", "numpy"]
        },
        source_sha256={str(p): digest(p) for p in (args.canon_root / "canondex").rglob("*.py")},
        script_sha256=digest(__file__),
        physics_steps=0,
        cases=[],
    )
    write_json(args.output / "report.json", report)

    def state():
        return np.r_[
            obj.data.root_link_pose_w.torch[0].detach().cpu().numpy().copy(),
            obj.data.root_link_vel_w.torch[0].detach().cpu().numpy().copy(),
        ]

    def advance():
        robot.write_data_to_sim()
        obj.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        obj.update(dt)

    def initialize(pose):
        obj.write_root_link_pose_to_sim_index(
            root_pose=torch.tensor(pose[None], dtype=torch.float32, device=obj.device)
        )
        obj.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=obj.device)
        )
        forward_scene(sim)
        obj.update(dt)
        np.testing.assert_allclose(state()[:3], pose[:3], atol=5e-7, rtol=0)
        np.testing.assert_allclose(state()[7:], 0.0, atol=1e-8, rtol=0)

    # Calibrate the applied gravity on the same unlocked native object.
    airborne = asset.pose_xyzw.copy()
    airborne[2] += 10
    initialize(airborne)
    calibration = []
    for _ in range(round(0.1 / dt)):
        advance()
        calibration.append(state())
    calibration = np.asarray(calibration)
    expected_vz = -10 * dt * np.arange(1, len(calibration) + 1)
    np.testing.assert_allclose(calibration[:, 9], expected_vz, atol=2e-5, rtol=0)
    np.savez_compressed(args.output / "freefall.npz", states_xyzw=calibration)
    report["freefall"] = dict(
        steps=len(calibration),
        measured_g_m_s2=float(-calibration[-1, 9] / 0.1),
        maximum_vertical_velocity_error_m_s=float(np.max(np.abs(calibration[:, 9] - expected_vz))),
    )
    report["physics_steps"] += len(calibration)

    for index in indices:
        pose_asset = ObjectAsset(dict(asset.spec, tabletop_pose_index=index), asset.path)
        pose = pose_asset.pose_xyzw.copy()
        initialize(pose)
        steps = round(args.seconds / dt)
        states = np.empty((steps + 1, 13))
        states[0] = state()
        counts = np.zeros((steps, 2), dtype=np.int32)
        for step in range(steps):
            advance()
            states[step + 1] = state()
            data = contacts.get_contact_data(dt=dt)
            raw_counts = data[4].numpy()
            if raw_counts.sum() >= 4096:
                raise RuntimeError("Native contact buffer full")
            counts[step] = [
                raw_counts[:, : len(floor_paths)].sum(),
                raw_counts[:, len(floor_paths) :].sum(),
            ]
            if counts[step, 1]:
                raise RuntimeError("Robot touched object during native rest measurement")
        if not np.isfinite(states).all():
            raise RuntimeError("Nonfinite native trajectory")
        times = np.arange(steps + 1) * dt
        filename = args.output / f"pose_{index:02d}.npz"
        save_trace(filename, times, states[:, :7], states[:, 7:], dt)
        np.savez_compressed(args.output / f"contacts_{index:02d}.npz", counts=counts)
        # Reuse our earlier metric helper, which expects WXYZ quaternions.
        wxyz = states[:, [0, 1, 2, 6, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
        normalized_q = states[:, 3:7] / np.linalg.norm(states[:, 3:7], axis=1, keepdims=True)
        full_angle = np.rad2deg(
            2 * np.arccos(np.clip(np.abs(normalized_q @ normalized_q[0]), 0, 1))
        )
        row = dict(
            pose_index=index,
            is_configured_default=index == default_index,
            initial_pose_world_xyzw=states[0, :7].tolist(),
            final_pose_world_xyzw=states[-1, :7].tolist(),
            physics_steps=steps,
            first_second_position_excursion_mm=float(
                np.linalg.norm(states[: round(1 / dt) + 1, :3] - states[0, :3], axis=1).max() * 1000
            ),
            whole_run_position_excursion_mm=float(
                np.linalg.norm(states[:, :3] - states[0, :3], axis=1).max() * 1000
            ),
            whole_run_rotation_excursion_deg=float(full_angle.max()),
            robot_contact_samples=int(counts[:, 1].sum()),
            last_second_steps_without_floor_contacts=int((counts[-round(1 / dt) :, 0] == 0).sum()),
            native_pose_velocity_stability=assess_stability(times, states[:, :7], states[:, 7:]),
            native_pose_stability=assess_stability(
                times, states[:, :7], states[:, 7:], policy="pose_window"
            ),
            trajectory=filename.name,
            trajectory_sha256=digest(filename),
            **measure(wxyz, dt),
        )
        report["physics_steps"] += steps
        report["cases"].append(row)
        write_json(args.output / "report.json", report)
        print(
            "CANONDEX_SUPPORT " + json.dumps(dict(object=args.object, device=args.device, **row)),
            flush=True,
        )
    report.update(complete=True, wall_s=time.perf_counter() - started)
    write_json(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canon-root", type=Path, default=Path("/home/wangrenpeng/CanonDex"))
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/mnt/hdd/tro_grasp/baselines/Dexonomy/assets/object/DGN_5k/processed_data"),
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--object", choices=["dgn_bottle", "dgn_can", "dgn_phone"], required=True)
    parser.add_argument("--pose-set", choices=["default", "all"], default="all")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.adapter = args.adapter.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "script_at_run.py").write_bytes(Path(__file__).read_bytes())
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.canon_root))
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=args.device)
    exit_code = 0
    try:
        run(args)
    except BaseException as exc:
        exit_code = 1
        write_json(args.output / "failure.json", dict(error=str(exc), type=type(exc).__name__))
        raise
    finally:
        launcher.app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
