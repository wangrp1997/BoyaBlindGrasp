"""Paper task semantics with explicitly identified, unpublished reconstruction settings.

The old ROS diagnostic environment stays in env.py. This module implements the
training task, including settled objects, palm-frame offsets, the fixed home lift
target, real CAD inner surfaces, domain randomization, and separate evaluation time.
"""

import copy
import hashlib
import json
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .arm_reaching import arm_reach_metadata, arm_reach_mode
from .collision_proxies import CollisionProxies, proxy_mode
from .contact_model import configure_normal_contacts, normal_contact_profile
from .control import GraspFSM, PalmController, Phase, VelocityTarget, velocity_reference_correction
from .datasets import sha256
from .episode_failure import REASONS, FailureEnd, FailureRegion
from .finger_drive import FingerDrive
from .mesh_normals import configure_polygon_normals, polygon_normal_mode
from .observations import JointHistory, PosturePrior
from .robot import (
    FINGER_JOINTS,
    HOME,
    MIMIC_JOINTS,
    RobotIndex,
    configure_integrator,
    configure_mimic_constraints,
    configure_wrist_constraints,
    integrator_mode,
    mimic_constraint_mode,
    repository_root,
)
from .settling import ResetNotSettledError, Settling, spawn_clearance, within_pose_window
from .support_poses import load_support_poses, reset_pose_attempts, spawn_orientation
from .surfaces import InnerSurfaces, coverage_contact_mode


def load_config(path=None):
    path = Path(path or repository_root() / "configs/reproduction.toml")
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    task = config["task"]
    FingerDrive.from_config(config)
    if config["simulation"].get("warp_collision_kernel", "legacy") not in (
        "legacy", "support_v1"
    ):
        raise ValueError("Unknown Warp collision kernel mode")
    Settling.from_task(task)
    spawn_clearance(task)
    spawn_orientation(task)
    arm_reach_mode(task)
    FailureEnd.from_task(task)
    coverage_contact_mode(task)
    mimic_constraint_mode(config["simulation"])
    integrator_mode(config["simulation"])
    polygon_normal_mode(config["simulation"])
    if (normal_contact_profile(config["simulation"]) == "discrete_resolved_v1"
            and integrator_mode(config["simulation"]) != "discrete"):
        raise ValueError("Resolved normal contact requires the discrete integrator")
    proxy_mode(config["objects"])
    if not np.isclose(task["physics_dt"] * task["policy_steps"], 0.084):
        raise ValueError("Reproduction must preserve the paper's 84 ms policy period")
    if task["history_frames"] != 5:
        raise ValueError("Paper student requires H=5")
    if not 0 <= task["gamma_low"] < task["gamma_high"] <= 1:
        raise ValueError("Invalid score hysteresis")
    if config["provenance"]["original_paper_environment"]:
        raise ValueError(
            "Original MJCF has not been obtained; do not label reconstruction original"
        )
    if task.get("palm_ik_reference", "measured") not in (
        "measured", "command", "bounded", "command_margin"
    ):
        raise ValueError("Unknown palm IK reference")
    for section, key in (
        ("randomization", "mass_multiplier"),
        ("randomization", "gain_multiplier"),
        ("randomization", "speed_multiplier"),
    ):
        low, high = config[section][key]
        if not 0 < low <= high:
            raise ValueError(f"Invalid {key}")
    if any(scale <= 0 for scale in config["objects"]["scales"]):
        raise ValueError("Object scales must be positive")
    return config


GEOM_FIELDS = ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound")
BODY_FIELDS = (
    "body_ipos",
    "body_iquat",
    "body_mass",
    "body_inertia",
    "body_invweight0",
    "body_subtreemass",
)


@dataclass
class ObjectVariant:
    object_id: str
    scale: float
    mesh_name: str
    vertices: np.ndarray
    geom: dict
    body: dict
    dof_invweight: np.ndarray
    source_sha256: str
    source_center: np.ndarray
    mesh_id: int = -1
    material_id: int = -1
    proxy_geometry: dict | None = None


class ObjectBank:
    """One topology, all audited object meshes, swappable parameters per world."""

    def __init__(self, data_root, config=None, object_ids=None, scales=None, dataset="ycb"):
        self.config = config or load_config()
        compilation = self.config["objects"].get(
            "collision_mesh_compilation", "referenced_only_legacy"
        )
        if compilation not in ("referenced_only_legacy", "all_convex_hulls_v1"):
            raise ValueError("Unknown object collision mesh compilation mode")
        force_hulls = compilation == "all_convex_hulls_v1"
        data_root = Path(data_root).resolve()
        if dataset not in ("ycb", "graspxl"):
            raise ValueError("Supported object datasets are YCB and GraspXL")
        root = data_root / dataset
        manifest = json.loads((root / "manifest.json").read_text())
        available = {entry["id"]: entry for entry in manifest["objects"] if entry.get("mesh")}
        wanted = object_ids or self.config["objects"]["ids"] or sorted(available)
        if not wanted or any(name not in available for name in wanted):
            raise ValueError("Requested object absent from the verified YCB manifest")
        self.variants = []
        source = repository_root() / "assets"
        robot = ET.parse(source / "robot.xml").getroot()
        robot.set("model", "boya_paper_reconstruction")
        robot.find("compiler").set("meshdir", str(source / "meshes"))
        scene = ET.parse(source / "scene.xml").getroot()
        for element in scene:
            if element.tag == "include":
                continue
            existing = robot.find(element.tag)
            if existing is not None and element.tag in ("asset", "worldbody"):
                existing.extend(copy.deepcopy(list(element)))
            else:
                robot.append(copy.deepcopy(element))
        assets = robot.find("asset")
        for object_id in wanted:
            entry = available[object_id]
            path = root / entry["mesh"]
            if sha256(path) != entry["mesh_sha256"]:
                raise ValueError(f"Object hash mismatch: {path}")
            texture = path.parent / "texture_map.png"
            material_name = "ycb_material_" + object_id
            if texture.is_file():
                texture_key = str(texture.relative_to(root))
                if sha256(texture) != entry["files_sha256"][texture_key]:
                    raise ValueError(f"Texture hash mismatch: {texture}")
                ET.SubElement(
                    assets, "texture", name="ycb_texture_" + object_id, type="2d", file=str(texture)
                )
                ET.SubElement(
                    assets, "material", name=material_name, texture="ycb_texture_" + object_id
                )
            else:
                ET.SubElement(assets, "material", name=material_name, rgba="0.7 0.5 0.2 1")
            for scale in scales or self.config["objects"]["scales"]:
                mesh_name = f"ycb_{len(self.variants)}"
                scale_text = " ".join([str(scale)] * 3)
                mesh_asset = ET.SubElement(
                    assets, "mesh", name=mesh_name, file=str(path), scale=scale_text
                )
                if force_hulls:
                    # Only mesh 0 is referenced by the initial collision geom.
                    # Convex inertia requests hull/polygon compilation even for
                    # the other assets. Physical body inertia is retained from
                    # the legacy template below, not inferred from this flag.
                    mesh_asset.set("inertia", "convex")
                minimal = ET.Element("mujoco")
                ET.SubElement(minimal, "compiler", angle="radian")
                asset = ET.SubElement(minimal, "asset")
                ET.SubElement(asset, "mesh", name="mesh", file=str(path), scale=scale_text)
                body = ET.SubElement(ET.SubElement(minimal, "worldbody"), "body", name="object")
                ET.SubElement(body, "freejoint")
                mass = self.config["objects"]["nominal_mass"] * scale**3
                template_geom = ET.SubElement(
                    body, "geom", type="mesh", mesh="mesh", mass=str(mass)
                )
                template = mujoco.MjModel.from_xml_string(ET.tostring(minimal, encoding="unicode"))
                source_center = template.body_ipos[1].copy()
                # Keep every source vertex and its orientation. Translate the local
                # object frame to the mesh-derived COM so object position/velocity
                # and a fixed palm offset have the same meaning across datasets.
                template_geom.set("pos", " ".join(str(-value) for value in source_center))
                template = mujoco.MjModel.from_xml_string(ET.tostring(minimal, encoding="unicode"))
                inertial_template = template
                if force_hulls:
                    asset.find("mesh").set("inertia", "convex")
                    template = mujoco.MjModel.from_xml_string(
                        ET.tostring(minimal, encoding="unicode")
                    )
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, template.geom_quat[0])
                vertices = template.mesh_vert @ rotation.reshape(3, 3).T + template.geom_pos[0]
                self.variants.append(
                    ObjectVariant(
                        object_id,
                        scale,
                        mesh_name,
                        vertices,
                        {
                            field: np.array(getattr(template, field)[0], copy=True)
                            for field in GEOM_FIELDS
                        },
                        {
                            field: np.array(getattr(inertial_template, field)[1], copy=True)
                            for field in BODY_FIELDS
                        },
                        inertial_template.dof_invweight0.copy(),
                        entry["mesh_sha256"],
                        source_center,
                    )
                )
        self.proxies = None
        if proxy_mode(self.config["objects"]) == "coacd_v1":
            self.proxies = CollisionProxies(self.config["objects"], self.variants)
            self.proxies.add_assets(assets, self.variants)
        object_body = robot.find("worldbody/body[@name='object']")
        collision = object_body.find("geom")
        collision.attrib.update(
            type="mesh",
            mesh=self.variants[0].mesh_name,
            group="3",
            mass=str(self.config["objects"]["nominal_mass"] * self.variants[0].scale ** 3),
        )
        collision.attrib.pop("size", None)
        collision.set("pos", " ".join(str(-value) for value in self.variants[0].source_center))
        visual = ET.SubElement(
            object_body,
            "geom",
            name="object_visual",
            type="mesh",
            mesh=self.variants[0].mesh_name,
            group="1",
            contype="0",
            conaffinity="0",
            mass="0",
        )
        material = "ycb_material_" + self.variants[0].object_id
        visual.set("material", material)
        visual.set("pos", collision.get("pos"))
        if self.proxies:
            self.proxies.configure_body(object_body, collision, self.variants[0])
        finger_drive = FingerDrive.from_config(self.config)
        finger_drive.configure_xml(robot)
        xml = ET.tostring(robot, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(xml)
        normal_report = configure_polygon_normals(self.model, self.config["simulation"])
        self.model.opt.timestep = self.config["task"]["physics_dt"]
        integrator = configure_integrator(self.model, self.config["simulation"])
        contact_report = configure_normal_contacts(self.model, self.config["simulation"])
        wrist_constraints = configure_wrist_constraints(self.model)
        mimic_constraints = configure_mimic_constraints(self.model, self.config["simulation"])
        self.index = RobotIndex(self.model)
        weights = self.config["coverage_weights"]
        names = [self.model.body(body).name for body in self.index.contact_bodies]
        if set(weights) != set(names) or any(not np.isfinite(v) or v < 0 for v in weights.values()):
            raise ValueError("Coverage weights must explicitly cover the Boya contact links")
        self.link_weights = np.array([weights[name] for name in names])
        self.object_geoms = (self.model.geom("object_geom").id, self.model.geom("object_visual").id)
        for variant in self.variants:
            variant.mesh_id = self.model.mesh(variant.mesh_name).id
            variant.material_id = self.model.material("ycb_material_" + variant.object_id).id
            if force_hulls and (
                self.model.mesh_graphadr[variant.mesh_id] < 0
                or self.model.mesh_polynum[variant.mesh_id] == 0
            ):
                raise ValueError(f"Missing compiled collision hull: {variant.mesh_name}")
        if self.proxies:
            self.proxies.bind(self.model, self.variants)
        self.object_surface_geoms = (
            {geom: self.object_geoms[1] for geom in self.proxies.geoms}
            if self.proxies else {}
        )
        self.support_quaternions, support_metadata = load_support_poses(
            self.config["task"], self.variants, self.proxies.digest if self.proxies else None
        )
        self.support_pose_counts = (
            np.asarray(support_metadata["support_pose_counts"], dtype=int)
            if support_metadata and "support_pose_counts" in support_metadata else None
        )
        contact_mode = coverage_contact_mode(self.config["task"])
        reach_metadata = arm_reach_metadata(self.config["task"])
        failure_metadata = FailureEnd.from_task(self.config["task"]).metadata()
        self.fingerprint = hashlib.sha256(
            (xml + json.dumps(wrist_constraints, sort_keys=True)
             + ("support_v1" if self.config["simulation"].get(
                 "warp_collision_kernel", "legacy"
             ) == "support_v1" else "")
             + (json.dumps(support_metadata, sort_keys=True) if support_metadata else "")
             + (contact_mode if contact_mode != "hand_midpoint_v1" else "")
             + (json.dumps(mimic_constraints, sort_keys=True) if mimic_constraints else "")
             + ((self.proxies.digest + "convex_union_lowest_v1") if self.proxies else "")
             + ("newell_v1" if normal_report else "")
             + (("reference_rigid_v1" if contact_report["mode"] == "reference_rigid_v1"
                 else json.dumps(contact_report, sort_keys=True)) if contact_report else "")
             + (integrator if integrator != "implicitfast" else "")
             + (json.dumps(reach_metadata, sort_keys=True) if reach_metadata else "")
             + (json.dumps(failure_metadata, sort_keys=True) if failure_metadata else "")
             + (json.dumps(finger_drive.metadata(), sort_keys=True)
                if finger_drive.enabled else "")).encode()
        ).hexdigest()
        self.metadata = {
            "object_dataset": dataset,
            "wrist_constraints": wrist_constraints,
            "object_frame": "mesh_com_v1",
            "frame_source": "mesh-derived COM; physical mass distribution is unpublished",
            "source_frame_centers": [
                {"id": v.object_id, "scale": v.scale, "translation": v.source_center.tolist()}
                for v in self.variants
            ],
            "dataset_selection": manifest.get("selection"),
            "scene_role": "paper_based_reconstruction",
            "original_paper_environment": False,
            "fingerprint": self.fingerprint,
            "objects": [
                {"id": v.object_id, "scale": v.scale, "source_sha256": v.source_sha256}
                for v in self.variants
            ],
            "mass_source": "configured nominal mass; original paper masses unpublished",
            "collision": "MuJoCo convex hull of source mesh; author's decomposition unknown",
            "collision_mesh_compilation": compilation,
            "object_inertia_source": (
                "legacy source-mesh template; preserved during hull compilation"
            ),
            "table_source": "user-specified ROS table; original paper geometry unknown",
        }
        if not force_hulls:
            # Exact legacy metadata is part of saved TaskSnapshot identities.
            self.metadata.pop("collision_mesh_compilation")
            self.metadata.pop("object_inertia_source")
        if finger_drive.enabled:
            self.metadata["finger_drive"] = finger_drive.metadata()
        kernel = self.config["simulation"].get("warp_collision_kernel", "legacy")
        if kernel != "legacy":
            self.metadata["warp_collision_kernel"] = kernel
        if support_metadata:
            self.metadata.update(support_metadata)
        if reach_metadata:
            self.metadata.update(reach_metadata)
        if failure_metadata:
            self.metadata.update(failure_metadata)
        if contact_mode != "hand_midpoint_v1":
            self.metadata["coverage_contact_mode"] = contact_mode
        if integrator != "implicitfast":
            self.metadata["integrator"] = integrator
        if mimic_constraints:
            self.metadata["mimic_constraints"] = mimic_constraints
        if normal_report:
            self.metadata["mesh_polygon_normal_mode"] = "newell_v1"
            self.metadata["mesh_polygon_normal_audit"] = normal_report
        if contact_report:
            self.metadata["normal_contact_profile"] = contact_report["mode"]
            self.metadata["normal_contact_audit"] = contact_report
        if self.proxies:
            self.metadata["collision_representation"] = "coacd_v1"
            self.metadata["collision_spawn"] = "convex_union_lowest_v1"
            self.metadata["collision_proxy_manifest_sha256"] = self.proxies.digest
            self.metadata["collision"] = "separate convex pieces; original mass/inertia/visual"


class PaperTaskEnv:
    def __init__(self, bank, *, evaluation=False, seed=0, prior=None):
        self.bank, self.config = bank, bank.config
        self.task, self.randomization = self.config["task"], self.config["randomization"]
        self.evaluation = evaluation
        self.model = copy.copy(bank.model)
        self.model.opt.timestep = self.task["physics_dt"]
        self.data = mujoco.MjData(self.model)
        self.index = RobotIndex(self.model)
        self.failure_settings = FailureEnd.from_task(self.task)
        if self.failure_settings.enabled:
            self.failure_region = FailureRegion.from_bank(bank)
        self.link_weights = bank.link_weights.copy()
        self.robot_act = np.r_[self.index.palm_act, self.index.finger_act]
        self.robot_qpos = np.r_[self.index.palm_qpos, self.index.finger_qpos]
        self.robot_dofs = np.r_[self.index.palm_dofs, self.index.finger_dofs]
        if not (
            np.all(self.model.actuator_gear[self.robot_act, 0] == 1)
            and np.all(self.model.actuator_gear[self.robot_act, 1:] == 0)
        ):
            raise ValueError("Velocity reference correction requires the audited unit-gear robot")
        self.palm = PalmController(
            self.model, self.index, HOME,
            reference=self.task.get("palm_ik_reference", "measured"),
        )
        pregrasp = self.config.get("pregrasp", {})
        if set(pregrasp) != set(FINGER_JOINTS):
            raise ValueError("Pregrasp must specify exactly the 16 named Boya finger joints")
        self.open_pose = np.array([pregrasp[name] for name in FINGER_JOINTS], dtype=float)
        if (
            not np.all(np.isfinite(self.open_pose))
            or np.any(self.open_pose < self.index.finger_limits[:, 0])
            or np.any(self.open_pose > self.index.finger_limits[:, 1])
        ):
            raise ValueError("Pregrasp must be finite and within Boya finger joint limits")
        self.prior = prior
        if self.prior is None and self.config["prior"]["path"]:
            self.prior = PosturePrior.load(
                self.config["prior"]["path"], self.config["prior"]["beta"]
            )
        self.history = JointHistory()
        self.rng = np.random.default_rng(seed)
        self.base_gain = self.model.actuator_gainprm.copy()
        self.base_bias = self.model.actuator_biasprm.copy()
        self.finger_drive = FingerDrive.from_config(self.config)
        self.reset(support_pose=0) if bank.support_pose_counts is not None else self.reset()
        self.surfaces = InnerSurfaces(
            self.model,
            self.data,
            self.index,
            self.task["surface_tolerance"],
            self.task["surface_normal_cosine"],
            coverage_contact_mode(self.task),
            object_surface_geoms=bank.object_surface_geoms,
        )

    @property
    def policy_dt(self):
        return self.task["physics_dt"] * self.task["policy_steps"]

    def _settle_initial_object(self, item, address, table_top, settings):
        table = self.model.geom("table").id
        dt = self.task["physics_dt"]
        minimum = round(settings.minimum / dt)
        maximum = round(settings.maximum / dt)
        required = max(1, int(np.ceil(settings.hold / dt)))
        consecutive = 0
        pose_reference = self.data.qpos[address:address + 7].copy()
        self.settling_steps = 0
        for step in range(maximum):
            mujoco.mj_step(self.model, self.data)
            self.settling_steps = step + 1
            if settings.mode == "fixed":
                continue
            velocity = self.data.qvel[self.index.object_dof:self.index.object_dof + 6]
            linear, angular = np.linalg.norm(velocity[:3]), np.linalg.norm(velocity[3:])
            position = self.data.qpos[address:address + 3]
            on_table = (
                position[2] >= table_top
                and np.all(abs(position[:2] - self.model.geom_pos[table, :2])
                           <= self.model.geom_size[table, :2])
            )
            if settings.mode == "pose_window_v1":
                stable = bool(within_pose_window(
                    self.data.qpos[address:address + 7], pose_reference, settings
                ))
                if not stable or not on_table:
                    pose_reference[:] = self.data.qpos[address:address + 7]
            else:
                stable = linear <= settings.linear_speed and angular <= settings.angular_speed
            consecutive = consecutive + 1 if stable and on_table else 0
            if self.settling_steps >= minimum and consecutive >= required:
                break
        else:
            if settings.mode != "fixed":
                raise ResetNotSettledError(
                    f"Object did not settle: {item.object_id} scale={item.scale}, "
                    f"linear={linear:.6g} m/s, angular={angular:.6g} rad/s, "
                    f"wait={settings.maximum:g} s"
                )

    def reset(self, *, seed=None, variant=None, randomize=True, support_pose=None):
        self.reset_ready = False
        if support_pose is not None and self.bank.support_pose_counts is None:
            raise ValueError("Explicit support pose requires the multi-pose mode")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.variant_index = (
            int(self.rng.integers(len(self.bank.variants))) if variant is None else variant
        )
        item = self.bank.variants[self.variant_index]
        self.variant = item
        randomized = randomize and not self.evaluation

        def sample(key):
            return self.rng.uniform(*self.randomization[key]) if randomized else 1.0

        self.mass_multiplier = sample("mass_multiplier")
        self.gain_multiplier = sample("gain_multiplier")
        self.speed_multiplier = sample("speed_multiplier")
        source_geoms = self.bank.object_geoms[1:] if self.bank.proxies else self.bank.object_geoms
        for geom in source_geoms:
            self.model.geom_dataid[geom] = item.mesh_id
            self.model.geom_matid[geom] = item.material_id
            for field in GEOM_FIELDS:
                getattr(self.model, field)[geom] = item.geom[field]
        if self.bank.proxies:
            self.bank.proxies.apply_cpu(self.model, self.variant_index)
        for field in BODY_FIELDS:
            value = item.body[field]
            if field in ("body_mass", "body_inertia", "body_subtreemass"):
                value = value * self.mass_multiplier
            getattr(self.model, field)[self.index.object_body] = value
        self.model.actuator_gainprm[:] = self.base_gain
        self.model.actuator_biasprm[:] = self.base_bias
        if not self.finger_drive.enabled:
            self.model.actuator_gainprm[self.index.finger_act] *= self.gain_multiplier
            self.model.actuator_biasprm[self.index.finger_act] *= self.gain_multiplier
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[self.index.palm_qpos] = HOME
        self.data.qpos[self.index.finger_qpos] = self.open_pose
        for child, parent in MIMIC_JOINTS:
            self.data.qpos[self.model.joint(child).qposadr] = self.data.qpos[
                self.model.joint(parent).qposadr
            ]
        self.data.ctrl[self.index.palm_act] = HOME
        self.data.ctrl[self.index.finger_act] = (
            0.0 if self.finger_drive.enabled else self.open_pose
        )
        xy = np.array(self.task["spawn_xy"], dtype=float)
        if randomized:
            xy += self.rng.uniform(-1, 1, 2) * self.task["spawn_halfwidth"]
        euler = np.zeros(3)
        if randomized:
            euler[:2] = self.rng.uniform(-1, 1, 2) * self.randomization["roll_pitch_halfwidth"]
            euler[2] = self.rng.uniform(-1, 1) * self.randomization["object_yaw_halfwidth"]
        settings = Settling.from_task(self.task)
        initial_qpos, initial_ctrl = self.data.qpos.copy(), self.data.ctrl.copy()
        self.support_pose_index = -1
        self.support_pose_rejections = 0
        attempts = reset_pose_attempts(self.task, support_pose)
        table = self.model.geom("table").id
        table_top = self.model.geom_pos[table, 2] + self.model.geom_size[table, 2]
        address = self.index.object_qpos
        support_vertices = (self.bank.proxies.support_vertices[self.variant_index]
                            if self.bank.proxies else item.vertices)
        for attempt in range(attempts):
            if attempt:
                # A rejected initialization starts a fresh proposal of the same
                # object/domain parameters. Never clip an accepted physical state.
                mujoco.mj_resetData(self.model, self.data)
                self.data.qpos[:] = initial_qpos
                self.data.ctrl[:] = initial_ctrl
                if randomized:
                    euler[2] = self.rng.uniform(-1, 1) * self.randomization[
                        "object_yaw_halfwidth"]
            quat, rotation = np.empty(4), np.empty(9)
            if self.bank.support_quaternions is None:
                mujoco.mju_euler2Quat(quat, euler, "xyz")
            else:
                template = self.bank.support_quaternions[self.variant_index]
                if self.bank.support_pose_counts is not None:
                    count = self.bank.support_pose_counts[self.variant_index]
                    index = int(self.rng.integers(count)) if support_pose is None else support_pose
                    if type(index) is not int or not 0 <= index < count:
                        raise ValueError("Support pose index outside this variant's pool")
                    self.support_pose_index = index
                    template = template[index]
                yaw = np.array([np.cos(euler[2] / 2), 0., 0., np.sin(euler[2] / 2)])
                mujoco.mju_mulQuat(quat, yaw, template)
            mujoco.mju_quat2Mat(rotation, quat)
            bottom = float(np.min((support_vertices @ rotation.reshape(3, 3).T)[:, 2]))
            self.data.qpos[address:address + 7] = [
                *xy, table_top - bottom + spawn_clearance(self.task), *quat]
            mujoco.mj_forward(self.model, self.data)
            try:
                self._settle_initial_object(item, address, table_top, settings)
            except ResetNotSettledError:
                self.support_pose_rejections += 1
                if attempt + 1 == attempts:
                    raise
            else:
                break
        mujoco.mj_forward(self.model, self.data)
        self.data.time = 0
        self.elapsed = self.hold_time = 0.0
        self.physics_steps = self.hold_steps = 0
        self.success = self.engaged = False
        if self.failure_settings.enabled:
            self.failure_elapsed = 0.
            self.failure_pending = self.failure_reason = 0
        self.attempts = 0
        self.fsm = GraspFSM(self.task["gamma_low"], self.task["gamma_high"])
        self.palm_command = self.data.ctrl[self.index.palm_act].copy()
        self.finger_target = VelocityTarget(
            self.open_pose if self.finger_drive.enabled else self.data.ctrl[self.index.finger_act],
            self.task["finger_speed"] * self.speed_multiplier,
            self.task["slowdown_distance"],
        )
        self.history.reset(self.data.qpos[self.index.finger_qpos], self.finger_target.q)
        self.reach_rotation = self.data.site_xmat[self.index.palm_site].reshape(3, 3).copy()
        self.home_palm = self.data.site_xpos[self.index.palm_site].copy()
        self.object_estimate = self.data.xpos[self.index.object_body].copy()
        offset = np.array(self.task["object_in_palm"], dtype=float)
        if randomized:
            offset += self.rng.uniform(-1, 1, 3) * self.randomization["palm_offset_halfwidth"]
        self.reach_position = self.object_estimate - self.reach_rotation @ offset
        if arm_reach_mode(self.task) != "initial_estimate":
            self.reach_offset_world = self.reach_rotation @ offset
        if arm_reach_mode(self.task) == "guarded_reacquire_v1":
            from .arm_recovery import RecoverySettings, initial_state

            self.recovery_settings = RecoverySettings.from_task(self.task)
            self.recovery_state = initial_state(self.object_estimate[None],
                                                 self.reach_position[None])
        # III-C specifies a fixed lift pose above HOME, independent of sampled spawn.
        self.lift_position = self.home_palm + [0, 0, self.task["lift_height"]]
        self.goal = self.lift_position + self.reach_rotation @ self.task["object_in_palm"]
        self.rest_height = float(self.object_estimate[2])
        self.reset_ready = True
        return self.observations() if hasattr(self, "surfaces") else None

    def refresh_reach_estimate(self, lifting=False):
        """Update only the optional arm's estimate/target; never edit physical state."""
        if arm_reach_mode(self.task) == "initial_estimate":
            return
        position = self.data.xpos[self.index.object_body]
        table = self.model.geom("table").id
        top = self.model.geom_pos[table, 2] + self.model.geom_size[table, 2]
        valid = (np.isfinite(position).all() and position[2] >= top
                 and (np.abs(position[:2] - self.model.geom_pos[table, :2])
                      <= self.model.geom_size[table, :2]).all())
        if arm_reach_mode(self.task) == "guarded_reacquire_v1":
            from .arm_recovery import advance

            self.recovery_state = advance(
                self.recovery_state, self.data.site_xpos[self.index.palm_site][None],
                position[None],
                self.data.qvel[self.index.object_dof:self.index.object_dof + 3][None],
                self.reach_offset_world[None], np.array([valid]), np.array([lifting]),
                self.policy_dt, self.recovery_settings)
            self.reach_position[:] = self.recovery_state["target"][0]
            if not self.recovery_state["engage_allowed"][0]:
                self.engaged = False
                self.fsm.phase = Phase.REACH
            if valid:
                self.object_estimate[:] = position
        elif valid:
            self.object_estimate[:] = position
            self.reach_position[:] = position - self.reach_offset_world

    def observations(self):
        contact, _ = self.surfaces.contacts(self.model, self.data, self.index)
        rotation = self.data.site_xmat[self.index.palm_site].reshape(3, 3)
        relative = rotation.T @ (
            self.data.xpos[self.index.object_body] - self.data.site_xpos[self.index.palm_site]
        )
        teacher = np.r_[contact, relative, self.data.qpos[self.index.finger_qpos]].astype(
            np.float32
        )
        return {
            "student": self.history.observation(),
            "teacher": teacher,
            "critic": np.r_[
                teacher,
                self.data.xpos[self.index.object_body],
                self.data.qvel[self.index.object_dof : self.index.object_dof + 3],
            ].astype(np.float32),
        }

    def update_failure_end(self):
        if not self.failure_settings.enabled:
            return False
        floor = self.model.geom("floor").id
        on_floor = any(c.dist <= 0 and (
            (int(c.geom1) == floor and self.model.geom_bodyid[c.geom2] == self.index.object_body)
            or (int(c.geom2) == floor and self.model.geom_bodyid[c.geom1] == self.index.object_body)
        ) for c in self.data.contact)
        found = int(self.failure_region.classify_numpy(
            self.data.xpos[self.index.object_body],
            self.failure_region.object_radii[self.variant_index], self.failure_settings, on_floor))
        self.failure_elapsed = (self.failure_elapsed + self.policy_dt
                                if found and self.failure_pending
                                else self.policy_dt if found else 0.)
        self.failure_pending = (self.failure_pending or found) if found else 0
        if found and self.failure_elapsed + 1e-6 >= self.failure_settings.persistence_seconds:
            self.failure_reason = self.failure_pending
        return self.failure_reason != 0

    def step(self, action, *, observer=None):
        if not self.reset_ready:
            raise ResetNotSettledError("Reset has not produced an accepted initial state")
        action = np.asarray(action, dtype=float)
        if action.shape != (17,) or not np.all(np.isfinite(action)) or not 0 <= action[-1] <= 1:
            raise ValueError("Expected 16 physical finger targets and a score in [0,1]")
        duration = (
            self.task["evaluation_seconds"] if self.evaluation else self.task["episode_seconds"]
        )
        if self.elapsed >= duration:
            raise RuntimeError("Episode ended; reset before stepping")
        if self.failure_settings.enabled and self.failure_reason:
            raise RuntimeError("Episode failed; reset before stepping")
        reward_dt = min(self.policy_dt, duration - self.elapsed)
        target = self.prior.project(action[:16]) if self.prior else action[:16]
        target = np.clip(target, self.index.finger_limits[:, 0], self.index.finger_limits[:, 1])
        previous = self.fsm.phase
        lifting = self.engaged and (
            action[-1] > self.task["gamma_high"] or
            (self.fsm.phase == Phase.LIFT and action[-1] >= self.task["gamma_low"]))
        self.refresh_reach_estimate(lifting=lifting)
        phase = self.fsm.update(float(action[-1])) if self.engaged else Phase.REACH
        self.attempts += int(previous != Phase.LIFT and phase == Phase.LIFT)
        goal = self.lift_position if phase == Phase.LIFT else self.reach_position
        if (
            not self.evaluation
            and self.rng.random() < self.randomization["disturbance_probability"]
        ):
            self.data.qvel[self.index.object_dof : self.index.object_dof + 3] += (
                self.rng.normal(size=3) * self.randomization["disturbance_velocity"]
            )
        wrist_violation = 0.0
        wrist_bounds = self.palm.limits[-2:]
        for _ in range(self.task["policy_steps"]):
            distance = np.linalg.norm(
                self.data.site_xpos[self.index.palm_site] - self.object_estimate
            )
            allowed = (not hasattr(self, "recovery_state")
                       or bool(self.recovery_state["engage_allowed"][0]))
            self.engaged = allowed and (self.engaged or distance < self.task["engage_distance"])
            previous_command = self.palm_command
            self.palm_command = self.palm.command(
                self.data, self.palm_command, goal, self.reach_rotation, self.task["physics_dt"]
            )
            palm_velocity = (self.palm_command - previous_command) / self.task["physics_dt"]
            command = self.finger_target.step(
                target if self.engaged else self.open_pose, self.task["physics_dt"]
            )
            self.data.ctrl[self.index.palm_act] = self.palm_command
            if self.finger_drive.voltage_motor:
                self.data.ctrl[self.index.finger_act] = self.finger_drive.voltage(
                    command, self.data.qpos[self.index.finger_qpos],
                    self.finger_target.velocity, self.gain_multiplier,
                )
            elif self.finger_drive.limited_velocity:
                drive = self.finger_drive
                request = drive.velocity_request(
                    command, self.data.qpos[self.index.finger_qpos],
                    self.finger_target.velocity, self.task["finger_speed"] * self.speed_multiplier,
                )
                ctrl, bias = drive.limited_velocity_control(
                    request, self.data.qvel[self.index.finger_dofs], self.gain_multiplier
                )
                if drive.mode == "limited_velocity_v2":
                    ctrl = request
                    self.model.actuator_gainprm[self.index.finger_act, 0] = -bias
                self.data.ctrl[self.index.finger_act] = ctrl
                self.model.actuator_biasprm[self.index.finger_act, 2] = bias
            elif self.finger_drive.implicit_velocity:
                drive = self.finger_drive
                mass = np.zeros((self.model.nv, self.model.nv))
                mujoco.mj_fullM(self.model, self.data, mass)
                ctrl, velocity_bias = drive.velocity_control(
                    mass[:self.index.object_dof, :self.index.object_dof],
                    self.index.finger_dofs, self.data.qpos[self.index.finger_qpos],
                    self.data.qvel[self.index.finger_dofs], command, self.finger_target.velocity,
                    self.task["finger_speed"] * self.speed_multiplier, self.gain_multiplier,
                    self.task["physics_dt"],
                )
                self.model.actuator_biasprm[self.index.finger_act, 2] = velocity_bias
                self.data.ctrl[self.index.finger_act] = ctrl
            else:
                self.data.ctrl[self.index.finger_act] = command
            servo_count = 8 if self.finger_drive.enabled else 24
            velocity_reference_correction(
                self.model,
                self.data,
                self.robot_act[:servo_count],
                self.robot_qpos[:servo_count],
                self.robot_dofs[:servo_count],
                np.r_[palm_velocity, self.finger_target.velocity][:servo_count],
            )
            mujoco.mj_step(self.model, self.data)
            if hasattr(self, "recovery_state"):
                self.recovery_state["contact"][0] |= any(
                    c.dist <= 0 and (
                        (self.model.geom_bodyid[c.geom1] == self.index.object_body
                         and self.model.geom_bodyid[c.geom2] in self.index.contact_bodies)
                        or (self.model.geom_bodyid[c.geom2] == self.index.object_body
                            and self.model.geom_bodyid[c.geom1] in self.index.contact_bodies))
                    for c in self.data.contact)
            wrist = self.data.qpos[self.index.palm_qpos[-2:]]
            wrist_violation = max(
                wrist_violation,
                float(np.maximum(wrist_bounds[:, 0] - wrist, wrist - wrist_bounds[:, 1]).max()),
            )
            position = self.data.qpos[self.index.object_qpos : self.index.object_qpos + 3]
            near = np.linalg.norm(position - self.goal) < self.task["goal_tolerance"]
            self.physics_steps += 1
            # A final action can straddle the nominal deadline. Late holds do not count.
            if self.physics_steps <= round(duration / self.task["physics_dt"]):
                self.hold_steps = self.hold_steps + 1 if near else 0
                self.hold_time = self.hold_steps * self.task["physics_dt"]
                self.success |= self.hold_steps >= round(
                    self.task["hold_seconds"] / self.task["physics_dt"]
                )
            if observer is not None:
                observer(self)
        mujoco.mj_forward(self.model, self.data)
        self.elapsed += self.policy_dt
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            raise FloatingPointError("Non-finite task state")
        tolerance = self.bank.metadata["wrist_constraints"]["violation_tolerance_rad"]
        if wrist_violation > tolerance:
            raise FloatingPointError(
                f"Actual Boya wrist angle exceeds hardware description bounds: "
                f"{np.rad2deg(wrist_violation):.3f} deg overrun during policy step"
            )
        self.history.append(self.data.qpos[self.index.finger_qpos], self.finger_target.q)
        _, inner = self.surfaces.contacts(self.model, self.data, self.index)
        position = self.data.xpos[self.index.object_body]
        terms = {
            "coverage": float(inner @ self.link_weights),
            "height": float(np.clip(position[2] - self.rest_height, 0, self.task["height_cap"])),
            "hold": float(np.linalg.norm(position - self.goal) < self.task["goal_tolerance"]),
        }
        reward = reward_dt * sum(terms[key] * self.task[key + "_weight"] for key in terms)
        # Success is an outcome, not an early terminal: sustained-hold rewards continue.
        info = {
            "success": bool(self.success),
            "attempts": self.attempts,
            "phase": phase.value,
            "engaged": bool(self.engaged),
            "reward_terms": terms,
            "object_id": self.variant.object_id,
            "object_scale": self.variant.scale,
            "prior": "retargeted_pca" if self.prior else "no_pca_ablation",
            "wrist_limit_violation_rad": wrist_violation,
            **self.config["provenance"],
        }
        if hasattr(self, "recovery_state"):
            info["arm_recovery_stage"] = int(self.recovery_state["stage"][0])
            info["arm_recovery_retries"] = int(self.recovery_state["retries"][0])
        terminated = self.update_failure_end()
        if self.failure_settings.enabled:
            info["failure_reason"] = self.failure_reason
            info["failure_reason_name"] = REASONS[self.failure_reason]
        return (self.observations(), reward, terminated,
                self.elapsed >= duration and not terminated, info)
