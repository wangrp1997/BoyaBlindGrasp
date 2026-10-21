#!/usr/bin/env python3
"""从当前 V3.2 xacro 生成左右手 MuJoCo 模型。

源文件是 dexhand_description/urdf/dexhand.urdf.xacro，经 xacro 展开。
不读取 mjcf/dexhand_lh.urdf、dexhand_rh.urdf 或 forearm_macro_for_mujoco.xacro。
网格指向 dexhand_description/meshes（安装后与 mjcf/v3_2 的相对路径仍是 ../../meshes）。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parents[2]
URDF_XACRO = PACKAGE_DIR / "urdf" / "dexhand.urdf.xacro"
MACRO_XACRO = PACKAGE_DIR / "urdf" / "dexhand_macro.xacro"
MESH_DIR = PACKAGE_DIR / "meshes"
OUT_DIR = Path(__file__).resolve().parent
MESHDIR = "../../meshes"
# 与旧 left/right_dexhand.xml 相同的场景安装姿态：把 URDF 竖直安装的手放到桌面操作常用的平放位姿。
# 使用 compiler eulerseq="XYZ"（外旋），对应 euler="π/2 0 -π/2"。
SCENE_MOUNT_EULER = "1.5708 0 -1.5708"

# 与 dexhand_joint_controller 的 joints 顺序一致。这些关节在硬件接口里不是从动关节。
ACTUATED_JOINTS = (
    "FAJ3",
    "FAJ1",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",
    "FFJ4",
    "FFJ3",
    "FFJ2",
    "MFJ4",
    "MFJ3",
    "MFJ2",
    "RFJ4",
    "RFJ3",
    "RFJ2",
    "LFJ4",
    "LFJ3",
    "LFJ2",
)
# URDF mimic 与 dexhand_hardware_interface 的 coupled_joint_names 一致。
MIMIC_JOINTS = (
    ("FFJ1", "FFJ2"),
    ("MFJ1", "MFJ2"),
    ("RFJ1", "RFJ2"),
    ("LFJ1", "LFJ2"),
)
COUPLED = {child for child, _parent in MIMIC_JOINTS}

# 位置伺服增益和粘性阻尼不是标定值，只让运动学原型在 CAD 惯量下可积分。
POSITION_KP = 10.0
JOINT_DAMPING = 0.05
# xacro 中 joint_effort。执行器力矩饱和使用该值，不另造力矩上限。
EFFORT_LIMIT = 10.0
MIMIC_SOLREF = (0.002, 1.0)
MIMIC_SOLIMP = (0.95, 0.995, 0.001, 0.5, 2.0)

TIP_BODIES = ("thtip", "fftip", "mftip", "rftip", "lftip", "palm", "central")
HEADER = """<!--
  Botyard V3.2 MuJoCo 模型，由 mjcf/v3_2/generate_mjcf.py 从当前 xacro 生成。
  这是运动学/驱动接口近似，不是标定后的绳索动力学。
  主动关节与 dexhand_joint_controller、硬件接口中的非从动关节一致。
  FFJ1/MFJ1/RFJ1/LFJ1 只保留 URDF mimic：q_child = q_parent（polycoef 0 1 0 0 0）。
  没有使用旧 MJCF 的耦合多项式，也没有臆造腱路、刚度、回差或触觉参数。
  位置执行器 kp 与关节 damping 是仿真伺服参数，见同目录 README.md。
  根连杆 fabase 带有场景安装姿态 euler="1.5708 0 -1.5708"（eulerseq=XYZ），
  与旧 MJCF 一致，便于桌面手操作；连杆相对关系仍来自当前 V3.2 URDF。
-->
"""


def die(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def assert_sources() -> None:
    text = MACRO_XACRO.read_text(encoding="utf-8")
    if "forearm_macro_for_mujoco.xacro" in text and "forearm_macro.xacro" not in text:
        die("dexhand_macro.xacro 仍在使用旧的 forearm_macro_for_mujoco.xacro")
    forearm_includes = (
        'filename="$(find dexhand_description)/urdf/forearm_macro.xacro"',
        'filename="$(find dexhand_description)/urdf/${dexhand_type}/forearm_macro.xacro"',
    )
    if not any(include in text for include in forearm_includes):
        die("dexhand_macro.xacro 没有包含当前 forearm_macro.xacro")
    if not URDF_XACRO.is_file():
        die(f"缺少 {URDF_XACRO}")
    if not MESH_DIR.is_dir():
        die(f"缺少网格目录 {MESH_DIR}")


def ensure_package_on_ament_path() -> None:
    try:
        from ament_index_python.packages import get_package_share_directory

        get_package_share_directory("dexhand_description")
        return
    except Exception:
        pass
    prefix = Path(tempfile.mkdtemp(prefix="ament_dexhand_"))
    resource = prefix / "share" / "ament_index" / "resource_index" / "packages"
    resource.mkdir(parents=True)
    (resource / "dexhand_description").touch()
    link = prefix / "share" / "dexhand_description"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(PACKAGE_DIR)
    os.environ["AMENT_PREFIX_PATH"] = str(prefix) + os.pathsep + os.environ.get(
        "AMENT_PREFIX_PATH", ""
    )


def export_urdf(use_left_hand: bool, destination: Path) -> None:
    ensure_package_on_ament_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "xacro",
        "dexhand_type:=gs_s1",
        f"use_left_hand:={'true' if use_left_hand else 'false'}",
        "use_ros2_control:=false",
        "use_gazebo:=false",
        "use_mock_dexhand:=false",
        str(URDF_XACRO),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        die(result.stderr.strip() or result.stdout.strip() or "xacro 失败")
    text = result.stdout.replace(str(URDF_XACRO), "dexhand_description/urdf/dexhand.urdf.xacro")
    destination.write_text(text, encoding="utf-8")
    if "ros2_control" in result.stdout or "gazebo" in result.stdout:
        die(f"{destination.name} 含有 ros2_control 或 gazebo 标签，展开参数不正确")


def urdf_with_mesh_files(urdf_path: Path) -> Path:
    tree = ET.parse(urdf_path)
    for mesh in tree.getroot().iter("mesh"):
        filename = mesh.attrib["filename"]
        marker = "meshes/"
        if marker not in filename:
            die(f"无法解析网格路径: {filename}")
        relative = filename.split(marker, 1)[1]
        mesh_path = MESH_DIR / relative
        if not mesh_path.is_file():
            die(f"V3.2 网格不存在: {mesh_path}")
        if "mjcf/meshes" in filename:
            die(f"网格指向了旧的 mjcf/meshes: {filename}")
        mesh.attrib["filename"] = str(mesh_path)
    handle = tempfile.NamedTemporaryFile(
        prefix="v32_", suffix=".urdf", mode="w", encoding="utf-8", delete=False
    )
    tree.write(handle, encoding="unicode", xml_declaration=True)
    handle.close()
    return Path(handle.name)


def graph_distance(parent: np.ndarray, first: int, second: int) -> int:
    seen = {}
    depth = 0
    node = int(first)
    while node != 0:
        seen[node] = depth
        node = int(parent[node])
        depth += 1
    depth = 0
    node = int(second)
    while node != 0:
        if node in seen:
            return depth + seen[node]
        node = int(parent[node])
        depth += 1
    return 99


def adjacent_excludes(model: mujoco.MjModel) -> list[tuple[str, str]]:
    """排除父连杆，以及限位采样中凸包互相穿透的距离为 2 的相邻连杆。"""
    data = mujoco.MjData(model)
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "world"
        for i in range(model.nbody)
    ]
    parent = model.body_parentid
    with_geom = {int(body_id) for body_id in model.geom_bodyid}
    pairs: set[tuple[str, str]] = set()
    for body_id in range(1, model.nbody):
        parent_id = int(parent[body_id])
        if body_id in with_geom and parent_id in with_geom:
            pairs.add(tuple(sorted((names[body_id], names[parent_id]))))

    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)
    ]
    poses = [np.zeros(model.nq)]
    for joint_id, name in enumerate(joint_names):
        if name in COUPLED:
            continue
        for value in (model.jnt_range[joint_id, 0], model.jnt_range[joint_id, 1]):
            qpos = np.zeros(model.nq)
            qpos[joint_id] = value
            for child, source in MIMIC_JOINTS:
                qpos[joint_names.index(child)] = qpos[joint_names.index(source)]
            poses.append(qpos)

    for qpos in poses:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        mujoco.mj_collision(model, data)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            if contact.dist >= -1e-5:
                continue
            body_a = int(model.geom_bodyid[contact.geom1])
            body_b = int(model.geom_bodyid[contact.geom2])
            if graph_distance(parent, body_a, body_b) <= 2:
                pairs.add(tuple(sorted((names[body_a], names[body_b]))))
    return sorted(pairs)


def build_spec(urdf_path: Path) -> tuple[mujoco.MjSpec, list[tuple[str, str]]]:
    mesh_urdf = urdf_with_mesh_files(urdf_path)
    try:
        spec = mujoco.MjSpec.from_file(str(mesh_urdf))
    finally:
        mesh_urdf.unlink(missing_ok=True)
    spec.compiler.fusestatic = False
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.gravity[:] = np.array([0.0, 0.0, -9.81])

    joint_names = {joint.name for joint in spec.joints if joint.name}
    missing = [name for name in ACTUATED_JOINTS if name not in joint_names]
    if missing:
        die(f"URDF 中缺少主动关节: {missing}")
    missing_coupled = [child for child, _source in MIMIC_JOINTS if child not in joint_names]
    if missing_coupled:
        die(f"URDF 中缺少从动关节: {missing_coupled}")

    damping = np.array([JOINT_DAMPING, 0.0, 0.0], dtype=float).reshape(3, 1)
    for joint in spec.joints:
        if joint.name:
            joint.damping = damping
    for name in ACTUATED_JOINTS:
        actuator = spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        actuator.set_to_position(kp=POSITION_KP)
        actuator.inheritrange = 1.0
        actuator.forcelimited = True
        actuator.forcerange[:] = np.array([-EFFORT_LIMIT, EFFORT_LIMIT])

    equality_by_child = {}
    for equality in spec.equalities:
        equality_by_child[equality.name1] = equality
    for child, source in MIMIC_JOINTS:
        equality = equality_by_child.get(child)
        if equality is None or equality.name2 != source:
            die(f"MuJoCo 没有导入 URDF mimic {child} <- {source}")
        poly = np.asarray(equality.data, dtype=float)[:5]
        if not np.allclose(poly, [0.0, 1.0, 0.0, 0.0, 0.0]):
            die(f"{child} 的 mimic 系数不是 URDF 的 1:1，实际为 {poly}")
        equality.name = f"mimic_{child}"
        equality.solref[:] = np.array(MIMIC_SOLREF)
        equality.solimp[:] = np.array(MIMIC_SOLIMP)

    excludes = adjacent_excludes(spec.compile())
    for body_a, body_b in excludes:
        spec.add_exclude(bodyname1=body_a, bodyname2=body_b)
    for body_name in TIP_BODIES:
        spec.body(body_name).add_site(
            name=f"{body_name}_frame",
            pos=[0.0, 0.0, 0.0],
            size=[0.0015, 0.0, 0.0],
            rgba=[0.9, 0.4, 0.1, 1.0],
        )
    return spec, excludes


def finalize_xml(spec: mujoco.MjSpec, model_name: str) -> str:
    xml = spec.to_xml()
    root = ET.fromstring(xml)
    root.set("model", model_name)
    compiler = root.find("compiler")
    if compiler is None:
        die("导出的 MJCF 没有 compiler")
    compiler.set("angle", "radian")
    compiler.set("meshdir", MESHDIR)
    compiler.set("fusestatic", "false")
    compiler.set("autolimits", "true")
    compiler.set("eulerseq", "XYZ")
    mesh_prefix = str(MESH_DIR) + "/"
    for mesh in root.find("asset").findall("mesh"):
        filename = mesh.attrib.get("file", "")
        if not filename.startswith(mesh_prefix):
            die(f"网格没有指向当前 meshes/: {filename}")
        mesh.set("file", filename[len(mesh_prefix) :])
    worldbody = root.find("worldbody")
    fabase = None if worldbody is None else worldbody.find("body[@name='fabase']")
    if fabase is None:
        die("导出的 MJCF 没有根连杆 fabase")
    # 与旧 MJCF 的 <body name="dexhand" euler="..."> 等价：只改场景安装，不改连杆相对坐标。
    fabase.set("euler", SCENE_MOUNT_EULER)
    for equality in root.find("equality").findall("joint"):
        equality.set("polycoef", "0 1 0 0 0")
    xml = ET.tostring(root, encoding="unicode")
    xml = '<?xml version="1.0"?>\n' + HEADER + xml
    if "mjcf/meshes" in xml or str(MESH_DIR) in xml:
        die("导出结果仍含绝对路径或旧网格目录")
    return xml + ("\n" if not xml.endswith("\n") else "")


def write_scene(path: Path, include_name: str, model_name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0"?>
<mujoco model="{model_name}">
  <include file="{include_name}"/>

  <statistic extent="0.4" center="-0.15 0 0.05"/>

  <visual>
    <rgba haze="0.15 0.25 0.35 1"/>
    <quality shadowsize="4096"/>
    <global azimuth="220" elevation="-30"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0.25 0.25 0.25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 1"/>
    <light pos="0.3 0 1.5" dir="0 0 -1" directional="true"/>
    <!-- 地面只用于查看。contype=0，避免和固定基座的凸包产生额外接触。手部碰撞仍在模型里。 -->
    <geom name="floor" type="plane" pos="0 0 -0.1" size="0 0 0.05" material="groundplane" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )


def generate_side(side: str, use_left_hand: bool) -> None:
    urdf_path = OUT_DIR / "urdf" / f"{side}_dexhand.urdf"
    export_urdf(use_left_hand, urdf_path)
    spec, excludes = build_spec(urdf_path)
    xml = finalize_xml(spec, f"botyard_v3_2_{side}")
    model_path = OUT_DIR / f"{side}_dexhand.xml"
    model_path.write_text(xml, encoding="utf-8")
    write_scene(OUT_DIR / f"scene_{side}.xml", model_path.name, f"botyard_v3_2_{side}_scene")
    # 重新加载，确认相对网格、执行器顺序和耦合都能编译。
    model = mujoco.MjModel.from_xml_path(str(model_path))
    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
    ]
    if tuple(actuator_names) != ACTUATED_JOINTS:
        die(f"{side} 执行器顺序为 {actuator_names}")
    print(f"{side}: joints={model.njnt} actuators={model.nu} equalities={model.neq} excludes={len(excludes)}")
    for body_a, body_b in excludes:
        print(f"  exclude {body_a} {body_b}")


def main() -> None:
    assert_sources()
    OUT_DIR.joinpath("urdf").mkdir(parents=True, exist_ok=True)
    generate_side("left", True)
    generate_side("right", False)
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
