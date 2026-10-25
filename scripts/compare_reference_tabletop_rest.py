"""Isolated tabletop-rest controls from pinned upstream object/support definitions.

This runs source-derived object/table fragments, not complete robot environments.
No rollout state editing, sleeping, object welding or external force is used.
"""

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256


def source(root, repo, path):
    return ET.parse(root / repo.replace("/", "__") / path).getroot()


def clean(node):
    result = copy.deepcopy(node)
    for item in result.iter():
        for key in ("material", "class", "childclass"):
            item.attrib.pop(key, None)
    return result


def build_scene(root, name):
    scene = ET.Element("mujoco", model=name)
    ET.SubElement(scene, "compiler", angle="radian")
    world = ET.SubElement(scene, "worldbody")
    if name == "fetch_pick_and_place":
        xml = source(root, "Farama-Foundation/Gymnasium-Robotics",
                     "gymnasium_robotics/envs/assets/fetch/pick_and_place.xml")
        scene.append(copy.deepcopy(xml.find("option")))
        world.append(clean(xml.find("worldbody/body[@name='table0']")))
        obj = clean(xml.find("worldbody/body[@name='object0']"))
        # Task initial_qpos; native _env_setup then advances 10 * 20 substeps.
        obj.set("pos", "1.25 0.53 0.4")
        warmup = 0.4
    elif name == "metaworld_pick_place":
        repo = "Farama-Foundation/Metaworld"
        xml = source(root, repo, "metaworld/assets/sawyer_xyz/sawyer_pick_place_v3.xml")
        basic = source(root, repo, "metaworld/assets/scene/basic_scene.xml")
        scene.append(copy.deepcopy(basic.find("option")))
        table = ET.SubElement(world, "body", pos="0 .6 0")
        table.append(clean(basic.find("worldbody/body[@name='tablelink']/geom[@group='4']")))
        obj = clean(xml.find("worldbody/body[@name='obj']"))
        warmup = 0.0
    elif name == "playground_panda_pick_cube":
        repo = "google-deepmind/mujoco_playground"
        prefix = "mujoco_playground/_src/manipulation/franka_emika_panda/xmls/"
        xml = source(root, repo, prefix + "mjx_single_cube.xml")
        basic = source(root, repo, prefix + "mjx_scene.xml")
        scene.append(copy.deepcopy(basic.find("option")))
        world.append(clean(basic.find("worldbody/geom[@name='floor']")))
        obj = clean(xml.find("worldbody/body[@name='box']"))
        # Official home keyframe has object x=0.7; object shape and z unchanged.
        obj.set("pos", "0.7 0 0.03")
        warmup = 0.0
    elif name == "robosuite_lift":
        repo = "ARISE-Initiative/robosuite"
        basic = source(root, repo, "robosuite/models/assets/base.xml")
        scene.append(copy.deepcopy(basic.find("option")))
        # Concrete midrange instance of Lift's [0.020, 0.022]^3 half-sizes.
        ET.SubElement(world, "geom", type="box", name="table", size=".4 .4 .025",
                      pos="0 0 .775", friction="1 .005 .0001")
        obj = ET.Element("body", name="cube", pos="0 0 .831")
        ET.SubElement(obj, "joint", type="free")
        ET.SubElement(obj, "geom", name="cube", type="box", size=".021 .021 .021",
                      density="1000", friction="1 .005 .0001", solref=".02 1",
                      solimp=".9 .95 .001")
        warmup = 0.0
    else:
        raise ValueError(name)
    world.append(obj)
    return scene, warmup


def metrics(states, dt):
    tail = states[-round(1 / dt) - 1:]
    quaternion = tail[:, 3:7].copy()
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    angle = 2 * np.arccos(np.clip(np.abs(quaternion @ quaternion[0]), 0, 1))
    quiet = ((np.linalg.norm(states[1:, 7:10], axis=1) <= 0.002)
             & (np.linalg.norm(states[1:, 10:13], axis=1) <= 0.02))
    longest = consecutive = 0
    for value in quiet:
        consecutive = consecutive + 1 if value else 0
        longest = max(longest, consecutive)
    return {
        "last_second_position_excursion_mm": float(
            np.linalg.norm(tail[:, :3] - tail[0, :3], axis=1).max() * 1000),
        "last_second_rotation_excursion_deg": float(np.rad2deg(angle).max()),
        "last_second_maximum_linear_mm_s": float(
            np.linalg.norm(tail[:, 7:10], axis=1).max() * 1000),
        "last_second_maximum_angular_rad_s": float(
            np.linalg.norm(tail[:, 10:13], axis=1).max()),
        "longest_original_velocity_hold_seconds": longest * dt,
        "meets_original_velocity_window": bool(longest * dt >= 0.2),
        "last_second_all_velocity_samples_quiet": bool(
            (np.linalg.norm(tail[:, 7:10], axis=1) <= 0.002).all()
            and (np.linalg.norm(tail[:, 10:13], axis=1) <= 0.02).all()),
    }


def run(model, initial, seconds, backend, collision_kernel="legacy"):
    dt = float(model.opt.timestep)
    steps = round(seconds / dt)
    states = np.empty((steps + 1, 13))
    states[0] = np.r_[initial.qpos, initial.qvel]
    counts = np.empty(steps, dtype=int)
    supports = np.empty(steps)
    if backend == "cpu":
        for index in range(steps):
            mujoco.mj_step(model, initial)
            states[index + 1] = np.r_[initial.qpos, initial.qvel]
            counts[index] = initial.ncon
            supports[index] = initial.qfrc_constraint[2]
    else:
        import mujoco_warp as mw
        import warp as wp

        from boya_blind_grasp.warp_backend import WarpPhysics

        physics = WarpPhysics(model, initial, worlds=1, contacts_per_world=32,
                              constraints_per_world=128, collision_kernel=collision_kernel)
        with wp.ScopedDevice(physics.device):
            mw.forward(physics.model, physics.data)
            with wp.ScopedCapture() as capture:
                mw.step(physics.model, physics.data)
            for index in range(steps):
                wp.capture_launch(capture.graph)
                states[index + 1] = np.r_[physics.data.qpos.numpy()[0],
                                          physics.data.qvel.numpy()[0]]
                counts[index] = physics.data.nacon.numpy()[0]
                supports[index] = physics.data.qfrc_constraint.numpy()[0, 2]
            if physics.data.overflow.numpy().any():
                raise RuntimeError("Reference diagnostic contact/constraint capacity overflow")
    return states, counts, supports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path,
                        default=Path("downloads/tabletop_environment_review_20261024"))
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    report = {"scope": __doc__, "mujoco_version": mujoco.__version__,
              "backend": args.backend, "script_sha256": sha256(__file__),
              "source_manifest_sha256": sha256(args.sources / "sources.json"),
              "sleep_enabled": False, "full_environments_executed": False, "results": []}
    for name in ("fetch_pick_and_place", "metaworld_pick_place",
                 "playground_panda_pick_cube", "robosuite_lift"):
        scene, warmup = build_scene(args.sources, name)
        xml = ET.tostring(scene, encoding="unicode")
        (args.output / f"{name}.xml").write_text(xml)
        model = mujoco.MjModel.from_xml_string(xml)
        for yaw in (0.0, 0.3, 0.7853981634, 1.7):
            data = mujoco.MjData(model)
            data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            # Fetch's native setup cache is built using the selected backend.
            if warmup:
                cached, _, _ = run(model, data, warmup, args.backend)
                data.qpos[:], data.qvel[:] = cached[-1, :7], cached[-1, 7:]
            states, contacts, force = run(model, data, args.seconds, args.backend)
            filename = f"{name}_yaw{yaw:g}.npz"
            np.savez_compressed(args.output / filename, states=states, contacts=contacts,
                                support_force_z_N=force)
            tail = round(1 / model.opt.timestep)
            row = {"reference": name, "yaw_rad": yaw, "physics_dt": model.opt.timestep,
                   "native_setup_seconds": warmup, "mass_kg": float(model.body_mass[-1]),
                   "last_second_steps_without_contacts": int((contacts[-tail:] == 0).sum()),
                   "last_second_mean_support_N": float(force[-tail:].mean()),
                   "trajectory": filename, **metrics(states, float(model.opt.timestep))}
            report["results"].append(row)
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
