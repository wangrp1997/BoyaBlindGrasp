#!/usr/bin/env python3
"""Snapshot local sources and build a portable UR16e + current Boya MJCF.

Reads sources only. Official DAE visual parts and their materials are converted
to OBJ; collision geometry stays separate. Runtime needs no ROS or COLLADA reader.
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


def convert_dae(source, directory, prefix):
    """Bake every COLLADA instance transform; retain material and normal indices."""
    import collada

    document = collada.Collada(str(source))
    if document.assetInfo.upaxis != "Z_UP" or document.assetInfo.unitmeter != 1:
        raise ValueError(f"Unsupported DAE coordinates: {source}")
    if document.images:
        raise ValueError(f"Textured DAE needs an explicit texture conversion: {source}")
    groups = {}
    for geometry in document.scene.objects("geometry"):
        for primitive in geometry.primitives():
            if hasattr(primitive, "triangleset"):
                primitive = primitive.triangleset()
            if not isinstance(primitive, collada.triangleset.BoundTriangleSet):
                # CAD construction lines have no surface and are not displayed by ROS either.
                continue
            material = primitive.material
            key = material.id if material else "default"
            rgba = material.effect.diffuse if material else (0.7, 0.7, 0.7, 1)
            group = groups.setdefault(key, {"rgba": rgba, "parts": []})
            vertices = np.asarray(primitive.vertex, dtype=float)
            faces = np.asarray(primitive.vertex_index)
            if primitive.original.normal is not None:
                # Inverse transpose, including any non-uniform instance scale.
                normals = primitive.original.normal @ np.linalg.inv(geometry.matrix[:3, :3])
                normal_indices = primitive.normal_index
            else:
                triangles = vertices[faces]
                normals = np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                )
                normal_indices = np.repeat(np.arange(len(faces))[:, None], 3, axis=1)
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(lengths, 1e-15)
            group["parts"].append((vertices, normals, faces, normal_indices))
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    for number, (material, group) in enumerate(sorted(groups.items())):
        path = directory / f"{prefix}_{number}.obj"
        vertex_offset = normal_offset = 1
        triangle_count = 0
        bounds = []
        with path.open("w") as stream:
            stream.write(f"# Derived from {source.name}; material {material}\n")
            for vertices, normals, faces, normal_indices in group["parts"]:
                for v in vertices:
                    stream.write(f"v {fmt(v)}\n")
                for n in normals:
                    stream.write(f"vn {fmt(n)}\n")
                for f, n in zip(faces + vertex_offset, normal_indices + normal_offset):
                    stream.write("f " + " ".join(f"{v}//{vn}" for v, vn in zip(f, n)) + "\n")
                vertex_offset += len(vertices)
                normal_offset += len(normals)
                triangle_count += len(faces)
                bounds.extend([vertices.min(axis=0), vertices.max(axis=0)])
        result.append(
            {
                "file": path,
                "material": material,
                "rgba": fmt(group["rgba"]),
                "triangles": triangle_count,
                "bounds": [np.min(bounds, axis=0).tolist(), np.max(bounds, axis=0).tolist()],
            }
        )
    if not result:
        raise ValueError(f"DAE has no surfaces: {source}")
    return result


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
        "visual_conversion": [],
        "scene_role": "ros_debug_only",
        "original_paper_environment": False,
        "adaptations": [
            "Current Botyard V3.2 right hand; not the older tendon-spin hand",
            "Removed standalone hand rotation; restored wrist_3 -> flange -> tool0 -> fabase",
            "Official UR DAE surfaces converted to material-separated OBJ with baked transforms",
            "Visual group 1: no collision/mass; collision group 3 hidden in normal renders",
            "Boya CAD and 218 mm forearm preserved; black display material lifted to charcoal",
            "Workspace: CanonDex ur_by.urdf.xacro; table 1.6 x 1.6 x 0.6 m; "
            "base (-0.6,0.15,0.6), yaw pi",
            "Local ROS table box also used for contact; not an original paper asset",
            "Debug table 1.4 x 1.4 m; y center=base y=0.15 m; top z=0.6 m",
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
    snapshot(
        args.canondex / "third_party/ur_ros2/ur_by_description/urdf/ur_by.urdf.xacro",
        "sources/canondex_ur_by.urdf.xacro",
    )
    snapshot(
        args.botyard / "dexhand_description/urdf/ur_with_dexhand.urdf.xacro",
        "sources/botyard_ur_with_dexhand.urdf.xacro",
    )
    snapshot(
        args.botyard / "dexhand_description/urdf/gs_s1/forearm_macro.xacro",
        "sources/boya_forearm_macro.xacro",
    )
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
        group="3",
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
    bodies = {
        "base_link": ET.SubElement(
            world,
            "body",
            name="base_link",
            pos="-0.6 0.15 0.6",
            quat=quaternion("0 0 3.141592653589793"),
        )
    }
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
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            path = Path(mesh.get("filename"))
            snapshot(path, f"sources/ur_visual/{path.parent.parent.name}_{path.name}")
            parts = convert_dae(path, out / "meshes/ur_visual", name)
            for index, part in enumerate(parts):
                mesh_name = f"visual_{name}_{index}"
                ET.SubElement(
                    assets,
                    "mesh",
                    name=mesh_name,
                    file=str(part["file"].relative_to(out / "meshes")),
                    scale=mesh.get("scale", "1 1 1"),
                )
                ET.SubElement(
                    body,
                    "geom",
                    name=mesh_name,
                    type="mesh",
                    mesh=mesh_name,
                    rgba=part["rgba"],
                    group="1",
                    contype="0",
                    conaffinity="0",
                    mass="0",
                    **origin(visual),
                )
                manifest["visual_conversion"].append(
                    {
                        **part,
                        "file": str(part["file"].relative_to(out)),
                        "link": name,
                        "source": str(path.resolve()),
                    }
                )

    # Keep the fixed tool frames visible in the model tree, rather than silently
    # collapsing away the flange and using an unexplained hand rotation.
    for name in ("flange", "tool0"):
        joint = joints[name]
        parent = bodies[joint.find("parent").get("link")]
        bodies[name] = ET.SubElement(parent, "body", name=name, **origin(joint))

    hand = ET.parse(hand_dir / "right_dexhand.xml").getroot()
    for mesh in hand.findall("asset/mesh"):
        target = f"meshes/boya/{mesh.get('file')}"
        snapshot(hand_dir / "../../meshes" / mesh.get("file"), target)
        mesh.set("file", target.removeprefix("meshes/"))
        assets.append(mesh)
    hand_root = hand.find("worldbody/body")
    for key in ("pos", "euler", "quat"):
        hand_root.attrib.pop(key, None)
    hand_root.attrib.update(pos="0 0 0", quat=quaternion("0 0 3.141592653589793"))
    for body in hand_root.iter("body"):
        body.set("gravcomp", "1")
    for number, geom in enumerate(list(hand_root.iter("geom"))):
        # The original CAD remains the physical mesh. Only the duplicated visual
        # gets a non-zero black level; it contributes neither mass nor contact.
        geom.set("name", f"boya_collision_{number}")
        geom.set("group", "3")
        visual = copy.deepcopy(geom)
        visual.set("name", f"boya_visual_{number}")
        visual.attrib.update(group="1", contype="0", conaffinity="0", mass="0")
        if geom.get("rgba") == "0 0 0 1":
            visual.set("rgba", "0.075 0.08 0.09 1")
        next(b for b in hand_root.iter("body") if geom in list(b)).append(visual)
    # The source compiler uses extrinsic XYZ; all internal source rotations are quaternions.
    if any("euler" in b.attrib for b in hand_root.iter("body")):
        raise ValueError("Unexpected source Euler frame; convert before attaching")
    hand_root.find(".//body[@name='palm']").append(
        ET.Element("site", name="palm_control", pos="0 0 0", size="0.005", rgba="1 0.3 0.1 1")
    )
    bodies["tool0"].append(hand_root)
    for tag in ("contact", "equality"):
        root.append(copy.deepcopy(hand.find(tag)))
    actuators.extend(copy.deepcopy(list(hand.find("actuator"))))
    ET.indent(root)
    ET.ElementTree(root).write(out / "robot.xml", encoding="utf-8", xml_declaration=True)

    scene = ET.Element("mujoco", model="boya_blind_grasp_primitive")
    ET.SubElement(scene, "include", file="robot.xml")
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(
        visual, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6", specular="0.2 0.2 0.2"
    )
    ET.SubElement(visual, "rgba", haze="0.8 0.85 0.9 1")
    scene_assets = ET.SubElement(scene, "asset")
    ET.SubElement(
        scene_assets,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.55 0.65 0.75",
        rgb2="0.9 0.93 0.96",
        width="512",
        height="3072",
    )
    ET.SubElement(
        scene_assets,
        "material",
        name="table_finish",
        rgba="0.9 0.9 0.9 1",
        specular="0.15",
        shininess="0.15",
    )
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "light", pos="-1 -1 3", dir="0.3 0.3 -1", diffuse="0.7 0.7 0.7")
    ET.SubElement(world, "light", pos="1 1 2.5", dir="-0.3 -0.3 -1", diffuse="0.4 0.4 0.4")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="3 3 0.05",
        rgba="0.35 0.39 0.43 1",
        group="0",
        contype="1",
        conaffinity="3",
    )
    ET.SubElement(
        world, "camera", name="overview", pos="1.1 -1.6 1.2", xyaxes="0.8 0.6 0 -0.3 0.4 0.866"
    )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos="-0.1 0.15 0.3",
        size="0.7 0.7 0.3",
        material="table_finish",
        group="0",
        contype="1",
        conaffinity="3",
    )
    obj = ET.SubElement(world, "body", name="object", pos="0 -0.025 0.631")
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
        group="0",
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
