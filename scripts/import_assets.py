#!/usr/bin/env python3
"""Snapshot local sources and build a portable UR16e + current Boya MJCF.

Reads sources only. DAE visuals are deliberately replaced by vendor collision
STLs for the arm; no xacro, ROS, Isaac or source checkout is needed afterwards.
"""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rotation(rpy):
    r, p, y = map(float, rpy.split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def quaternion(rpy):
    r, p, y = np.array(list(map(float, rpy.split()))) / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return fmt(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def fmt(values):
    return " ".join(f"{v:.12g}" for v in values)


def origin(element):
    node = element.find("origin")
    return (
        {}
        if node is None
        else {"pos": node.get("xyz", "0 0 0"), "quat": quaternion(node.get("rpy", "0 0 0"))}
    )


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canondex", type=Path, default=Path.home() / "Projects/CanonDex")
    parser.add_argument("--botyard", type=Path, default=Path.home() / "botyard_ws/src/ros2_botyard")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "assets"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite asset snapshot: {out}")
    out.mkdir(parents=True)
    manifest = {
        "sources": [],
        "repositories": {},
        "adaptations": [
            "Current Botyard V3.2 right hand; not the older tendon-spin hand",
            "Removed standalone desktop hand rotation; attached at CanonDex arm_to_boya",
            "UR arm geometry rendered with vendor collision STLs; DAE visuals omitted",
            "UR PD: kp=2000, kv=100, armature=0.1; engineering defaults",
            "Gravity compensation on all robot bodies; source hand servo law retained",
            "Hand CAD inertias, kp=10, damping=0.05 and limit=10 are uncalibrated",
            "Added non-colliding palm_control site and free primitive object; no object weld",
        ],
    }

    def snapshot(source, target):
        source, target = source.resolve(), out / target
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest["sources"].append(
            {"source": str(source), "sha256": sha(source), "snapshot": str(target.relative_to(out))}
        )
        return target

    urdf = args.canondex / "outputs/ur16e_boya.urdf"
    hand_dir = args.botyard / "dexhand_description/mjcf/v3_2"
    snapshot(urdf, "sources/ur16e_boya.urdf")
    snapshot(hand_dir / "right_dexhand.xml", "sources/boya_v3_2_right.xml")
    for name in ("README.md", "generate_mjcf.py"):
        snapshot(hand_dir / name, f"sources/boya_{name}")
    snapshot(args.botyard / "dexhand_description/package.xml", "sources/boya_package.xml")
    snapshot(
        args.botyard / "dexhand_bringup/config/dexhand_controller.yaml",
        "sources/dexhand_controller.yaml",
    )
    snapshot(
        args.canondex / "third_party/ur_ros2/ur_by_moveit_config/config/ur_with_dexhand.srdf",
        "sources/arm_home.srdf",
    )
    vendor = args.canondex / "third_party/Universal_Robots_ROS2_Description"
    snapshot(vendor / "LICENSE", "sources/Universal_Robots_LICENSE")
    for label, path in (("CanonDex", args.canondex), ("Botyard", args.botyard), ("UR", vendor)):
        manifest["repositories"][label] = {"path": str(path), "commit": revision(path)}

    root = ET.Element("mujoco", model="ur16e_boya_v3_2")
    ET.SubElement(
        root, "compiler", angle="radian", meshdir="meshes", autolimits="true", fusestatic="false"
    )
    ET.SubElement(
        root,
        "option",
        timestep="0.001",
        integrator="implicitfast",
        cone="elliptic",
        solver="Newton",
        iterations="50",
        gravity="0 0 -9.81",
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default,
        "geom",
        friction="0.5 0 0",
        condim="3",
        solref="0.008 1",
        contype="2",
        conaffinity="3",
    )
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    actuators = ET.SubElement(root, "actuator")
    source = ET.parse(urdf).getroot()
    links = {link.get("name"): link for link in source.findall("link")}
    joints = {j.find("child").get("link"): j for j in source.findall("joint")}
    order = [
        "base_link_inertia",
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
    ]
    bodies = {"base_link": ET.SubElement(world, "body", name="base_link")}
    for name in order:
        link, joint = links[name], joints[name]
        parent = bodies[joint.find("parent").get("link")]
        body = ET.SubElement(parent, "body", name=name, gravcomp="1", **origin(joint))
        bodies[name] = body
        inertial = link.find("inertial")
        values = inertial.find("inertia").attrib
        matrix = np.array(
            [
                [float(values[k]) for k in keys]
                for keys in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"), ("ixz", "iyz", "izz"))
            ]
        )
        inertial_origin = inertial.find("origin")
        rot = rotation(inertial_origin.get("rpy", "0 0 0"))
        matrix = rot @ matrix @ rot.T
        ET.SubElement(
            body,
            "inertial",
            pos=inertial_origin.get("xyz", "0 0 0"),
            mass=inertial.find("mass").get("value"),
            fullinertia=fmt(matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
        )
        if joint.get("type") != "fixed":
            limit = joint.find("limit")
            joint_name = joint.get("name")
            ET.SubElement(
                body,
                "joint",
                name=joint_name,
                axis=joint.find("axis").get("xyz"),
                range=f"{limit.get('lower')} {limit.get('upper')}",
                armature="0.1",
            )
            ET.SubElement(
                actuators,
                "position",
                name=joint_name,
                joint=joint_name,
                kp="2000",
                kv="100",
                forcerange=f"-{limit.get('effort')} {limit.get('effort')}",
            )
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                raise ValueError(f"Non-mesh arm collision not implemented: {name}")
            path = Path(mesh.get("filename"))
            target = f"meshes/ur/{path.parent.parent.name}_{path.name}"
            snapshot(path, target)
            mesh_name = f"ur_{name}"
            ET.SubElement(assets, "mesh", name=mesh_name, file=target.removeprefix("meshes/"))
            ET.SubElement(
                body,
                "geom",
                name=f"collision_{name}",
                type="mesh",
                mesh=mesh_name,
                rgba="0.45 0.65 0.75 1",
                **origin(collision),
            )

    hand = ET.parse(hand_dir / "right_dexhand.xml").getroot()
    for mesh in hand.findall("asset/mesh"):
        target = f"meshes/boya/{mesh.get('file')}"
        snapshot(hand_dir / "../../meshes" / mesh.get("file"), target)
        mesh.set("file", target.removeprefix("meshes/"))
        assets.append(mesh)
    hand_root = hand.find("worldbody/body")
    for key in ("pos", "euler", "quat"):
        hand_root.attrib.pop(key, None)
    hand_root.attrib.update(origin(joints["fabase"]))
    for body in hand_root.iter("body"):
        body.set("gravcomp", "1")
    # The source compiler uses extrinsic XYZ; all internal source rotations are quaternions.
    if any("euler" in b.attrib for b in hand_root.iter("body")):
        raise ValueError("Unexpected source Euler frame; convert before attaching")
    hand_root.find(".//body[@name='palm']").append(
        ET.Element("site", name="palm_control", pos="0 0 0", size="0.005", rgba="1 0.3 0.1 1")
    )
    bodies["wrist_3_link"].append(hand_root)
    for tag in ("contact", "equality"):
        root.append(copy.deepcopy(hand.find(tag)))
    actuators.extend(copy.deepcopy(list(hand.find("actuator"))))
    ET.indent(root)
    ET.ElementTree(root).write(out / "robot.xml", encoding="utf-8", xml_declaration=True)

    scene = ET.Element("mujoco", model="boya_blind_grasp_primitive")
    ET.SubElement(scene, "include", file="robot.xml")
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "light", pos="-0.4 -0.3 2", dir="0 0 -1")
    ET.SubElement(
        world, "camera", name="overview", pos="1.1 -1.6 1.2", xyaxes="0.8 0.6 0 -0.3 0.4 0.866"
    )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos="-0.55 -0.2 0.275",
        size="0.4 0.45 0.025",
        rgba="0.45 0.36 0.26 1",
        contype="1",
        conaffinity="3",
    )
    obj = ET.SubElement(world, "body", name="object", pos="-0.6 0.17 0.331")
    ET.SubElement(obj, "freejoint", name="object_free")
    ET.SubElement(
        obj,
        "geom",
        name="object_geom",
        type="box",
        size="0.025 0.025 0.03",
        mass="0.08",
        rgba="0.8 0.3 0.15 1",
        contype="1",
        conaffinity="3",
    )
    ET.indent(scene)
    ET.ElementTree(scene).write(out / "scene.xml", encoding="utf-8", xml_declaration=True)
    manifest["snapshot_sha256"] = {
        str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(out), "files": len(manifest["snapshot_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
