"""Offline dex-retargeting adapter; this does not control the simulation robot.

The original paper does not specify its retargeting objective. Coordinate/bone
normalization and optimizer choices here are explicit Boya adaptations. The
derived palm-rooted URDF is kinematics only; the source robot remains untouched.
"""

import copy
import importlib.metadata
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .datasets import sha256
from .env import BlindGraspEnv
from .prior import DEXYCB_FINGERS, hand_frame, load_dexycb_joints
from .robot import FINGER_JOINTS, MIMIC_JOINTS, repository_root

MODES = ("position", "vector", "dexpilot")
LINK_NAMES = ("palm",) + tuple(
    finger + part for finger in DEXYCB_FINGERS for part in ("proximal", "middle", "distal", "tip")
)
FIT_INDICES = np.array([i for i in range(1, 21) if i % 4 != 1])
TIP_INDICES = np.array([4, 8, 12, 16, 20])


def derive_hand_urdf(output):
    """Extract the palm subtree, including source fixed tip frames and mimic tags."""
    source = repository_root() / "assets/sources/ur16e_boya.urdf"
    tree = ET.parse(source).getroot()
    links = {"palm"}
    selected = []
    pending = list(tree.findall("joint"))
    while pending:
        found = [j for j in pending if j.find("parent").get("link") in links]
        if not found:
            break
        for joint in found:
            links.add(joint.find("child").get("link"))
            selected.append(copy.deepcopy(joint))
            pending.remove(joint)
    model = ET.Element("robot", name="boya_v3_2_right_palm_kinematics")
    for link in tree.findall("link"):
        if link.get("name") in links:
            # No upstream absolute mesh filenames, physics or collision proxies.
            ET.SubElement(model, "link", name=link.get("name"))
    model.extend(selected)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(model)
    ET.ElementTree(model).write(output, encoding="utf-8", xml_declaration=True)
    return {
        "source": str(source.relative_to(repository_root())),
        "source_sha256": sha256(source),
        "derived_sha256": sha256(output),
        "root": "palm",
        "purpose": "offline kinematics only; not runtime wrist locking",
    }


class BoyaHandGeometry:
    """Common 21 landmarks and real collision meshes, independent of optimizer loss."""

    def __init__(self):
        env = BlindGraspEnv()
        self.model, self.data, self.index = env.model, env.data, env.index
        self.body_ids = [self.model.body(name).id for name in LINK_NAMES]
        self.limits = self.index.finger_limits.copy()
        self.neutral = np.zeros(16)
        self.neutral_points = self.forward(self.neutral)
        # The anatomical axes are also fitted to the robot's neutral MCP frames.
        # This avoids assuming that CAD palm axes exactly equal human palm axes.
        x = self.neutral_points[17] - self.neutral_points[5]
        x /= np.linalg.norm(x)
        z = self.neutral_points[9].copy()
        z -= x * (z @ x)
        z /= np.linalg.norm(z)
        self.anatomical_basis = np.column_stack((x, np.cross(z, x), z))
        self.lengths = np.array(
            [
                np.linalg.norm(np.diff(self.neutral_points[list(ids)], axis=0), axis=1)
                for ids in DEXYCB_FINGERS.values()
            ]
        )
        self.scale_m = float(np.linalg.norm(self.neutral_points[12]))

    def forward(self, posture):
        posture = np.asarray(posture, dtype=float)
        if posture.shape != (16,) or not np.all(np.isfinite(posture)):
            raise ValueError("Expected 16 finite Boya finger angles")
        self.data.qpos[self.index.finger_qpos] = posture
        for child, parent in MIMIC_JOINTS:
            self.data.qpos[self.model.joint(child).qposadr] = posture[FINGER_JOINTS.index(parent)]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        rotation = self.data.xmat[self.body_ids[0]].reshape(3, 3)
        return (self.data.xpos[self.body_ids] - self.data.xpos[self.body_ids[0]]) @ rotation

    def targets(self, joints, *, normalization="bone", scale=1.0):
        """Build explicit, comparable offline targets without changing the default.

        ``bone`` is the original fixed-MCP, per-segment reconstruction. ``uniform``
        retains human relative geometry up to one scale. ``uniform_mcp`` changes
        only MCP anchoring relative to uniform. ``bone_wrist`` removes MCP
        anchoring while retaining bone replacement, completing the 2x2 contrast.
        ``uniform_palm`` preserves all nonroot relative geometry but replaces
        point 0 with an explicit diagnostic palm proxy derived from MCP centers.
        """
        if normalization not in ("bone", "bone_wrist", "uniform", "uniform_mcp", "uniform_palm"):
            raise ValueError("Unknown target normalization")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Target scale must be finite and positive")
        if normalization in ("bone", "bone_wrist") and scale != 1.0:
            raise ValueError("Bone normalization replaces segment lengths; use scale=1")
        local = hand_frame(joints) @ self.anatomical_basis.T
        if normalization == "uniform":
            return local * scale
        if normalization == "uniform_palm":
            # Diagnostic palm proxy: keep all 20 nonroot points rigid relative
            # to one another, aligning their MCP centroid with the robot's
            # neutral MCP centroid. Point 0 now denotes a derived palm proxy,
            # not the measured human wrist. No per-finger bone replacement.
            goals = local * scale
            mcp = [5, 9, 13, 17]
            goals[1:] += self.neutral_points[mcp].mean(axis=0) - goals[mcp].mean(axis=0)
            goals[0] = 0
            return goals
        if normalization == "uniform_mcp":
            goals = local * scale
            for indices in DEXYCB_FINGERS.values():
                goals[list(indices)] = self.neutral_points[indices[0]] + scale * (
                    local[list(indices)] - local[indices[0]]
                )
            return goals
        goals = local.copy() if normalization == "bone_wrist" else self.neutral_points.copy()
        for i, indices in enumerate(DEXYCB_FINGERS.values()):
            direction = np.diff(local[list(indices)], axis=0)
            lengths = np.linalg.norm(direction, axis=1, keepdims=True)
            if np.min(lengths) < 1e-8:
                raise ValueError("Collapsed human finger segment")
            goals[list(indices[1:])] = goals[indices[0]] + np.cumsum(
                direction / lengths * self.lengths[i, :, None], axis=0
            )
        return goals

    def self_penetration(self):
        # Kinematic audit at imposed q: no PD stepping and no object-grasp claim.
        mujoco.mj_collision(self.model, self.data)
        maximum, pair = 0.0, None
        hand = set(self.index.contact_bodies)
        for c in self.data.contact:
            a, b = [int(self.model.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
            if a in hand and b in hand and -c.dist > maximum:
                maximum = float(-c.dist)
                pair = [self.model.body(a).name, self.model.body(b).name]
        return maximum, pair


class DexBoyaRetargeter:
    """Use upstream objectives with strict bounds and explicit NLopt failure status.

    We invoke the upstream objective and NLopt directly because Optimizer.retarget
    catches RuntimeError and silently substitutes last_qpos. Low-pass filtering
    is disabled during comparison; each sequence resets both q and DexPilot's
    projection hysteresis. No library source is patched.
    """

    def __init__(
        self, mode, urdf_path, *, max_evaluations=300, free_root=False, function_tolerance=1e-10
    ):
        from dex_retargeting.retargeting_config import RetargetingConfig

        if mode not in MODES:
            raise ValueError(f"Unknown retargeting mode: {mode}")
        if not np.isfinite(function_tolerance) or function_tolerance <= 0:
            raise ValueError("Function tolerance must be finite and positive")
        self.mode = mode
        self.free_root = bool(free_root)
        common = {
            "type": mode,
            "urdf_path": str(Path(urdf_path).resolve()),
            "target_joint_names": list(FINGER_JOINTS),
            "low_pass_alpha": -1,
            "ignore_mimic_joint": False,
            "has_joint_limits": True,
            # Offline pose accuracy: upstream adds normal_delta to the
            # gradient but not the scalar objective. Disable that term;
            # retain previous-pose initialization and audit continuity.
            "normal_delta": 0.0,
            "add_dummy_free_joint": self.free_root,
        }
        if mode == "position":
            common.update(
                target_link_names=[LINK_NAMES[i] for i in FIT_INDICES],
                target_link_human_indices=FIT_INDICES,
            )
        elif mode == "vector":
            from dex_retargeting.optimizer import DexPilotOptimizer

            origins, tasks = DexPilotOptimizer.generate_link_indices(5)
            landmarks = np.array([0, *TIP_INDICES])
            self.vector_indices = landmarks[np.array([origins, tasks])]
            common.update(
                target_origin_link_names=[LINK_NAMES[i] for i in self.vector_indices[0]],
                target_task_link_names=[LINK_NAMES[i] for i in self.vector_indices[1]],
                target_link_human_indices=self.vector_indices,
            )
        else:
            common.update(
                finger_tip_link_names=[LINK_NAMES[i] for i in TIP_INDICES], wrist_link_name="palm"
            )
        self.sequence = RetargetingConfig.from_dict(common).build()
        self.optimizer = self.sequence.optimizer
        # In pinned 0.5.0 RetargetingConfig.build does not pass normal_delta to
        # DexPilotOptimizer. Set it explicitly for scalar/gradient consistency.
        self.optimizer.norm_delta = 0.0
        self.robot = self.optimizer.robot
        names = self.optimizer.target_joint_names
        self.finger_parameters = np.array([names.index(name) for name in FINGER_JOINTS])
        self.root_parameters = np.array(
            [i for i, name in enumerate(names) if name not in FINGER_JOINTS], dtype=int
        )
        self.parameter_limits = self.robot.joint_limits[self.optimizer.idx_pin2target].copy()
        if self.free_root and mode != "position":
            # Vector differences cancel global translation. Fix these three
            # unobservable dummy coordinates, retaining free orientation.
            translations = [i for i, name in enumerate(names) if "_translation_joint" in name]
            self.parameter_limits[translations] = 0.0
        self.limits = self.parameter_limits[self.finger_parameters].copy()
        self.optimizer.set_joint_limit(self.parameter_limits, epsilon=0)
        self.optimizer.opt.set_maxeval(max_evaluations)
        self.optimizer.opt.set_ftol_abs(function_tolerance)
        self.optimizer.opt.set_ftol_rel(1e-8)
        self.optimizer.opt.set_xtol_rel(1e-6)
        self.landmark_ids = [self.robot.get_link_index(name) for name in LINK_NAMES]
        self.reset()

    def reset(self):
        self.last = np.zeros(len(self.optimizer.target_joint_names))
        if self.mode == "dexpilot":
            self.optimizer.projected.fill(False)

    def robot_qpos(self, posture, *, root=None):
        posture = np.asarray(posture, dtype=float)
        if posture.shape != (16,) or not np.all(np.isfinite(posture)):
            raise ValueError("Expected 16 finite Boya finger angles")
        parameters = np.zeros(len(self.last))
        parameters[self.finger_parameters] = posture
        if root is not None:
            root = np.asarray(root, dtype=float)
            if root.shape != (len(self.root_parameters),) or not np.all(np.isfinite(root)):
                raise ValueError("Root parameter count differs from offline model")
            parameters[self.root_parameters] = root
        qpos = np.zeros(self.robot.dof)
        qpos[self.optimizer.idx_pin2target] = parameters
        return self.optimizer.adaptor.forward_qpos(qpos)

    def forward(self, posture, *, root=None):
        self.robot.compute_forward_kinematics(self.robot_qpos(posture, root=root))
        return np.array([self.robot.get_link_pose(i)[:3, 3] for i in self.landmark_ids])

    def palm_transform(self, *, root=None):
        """Offline root transform; this never commands the arm or the two wrists."""
        self.robot.compute_forward_kinematics(self.robot_qpos(np.zeros(16), root=root))
        return self.robot.get_link_pose(self.landmark_ids[0]).copy()

    def objective(self, targets):
        """Expose the upstream objective for explicit offline diagnostic terms."""
        if self.mode == "position":
            reference = targets[FIT_INDICES]
        else:
            indices = self.optimizer.target_link_human_indices
            reference = targets[indices[1]] - targets[indices[0]]
        return self.optimizer.get_objective_function(
            reference.astype(np.float32), np.empty(0), self.last.copy()
        )

    def solve(self, targets):
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (21, 3) or not np.all(np.isfinite(targets)):
            raise ValueError("Expected finite normalized 21-point target")
        objective = self.objective(targets)
        opt = self.optimizer.opt
        opt.set_min_objective(objective)
        parameters = np.asarray(opt.optimize(self.last.copy()))
        status = int(opt.last_optimize_result())
        if status <= 0 or not np.all(np.isfinite(parameters)):
            raise RuntimeError(f"NLopt failed with status {status}")
        violation = np.maximum(
            self.parameter_limits[:, 0] - parameters, parameters - self.parameter_limits[:, 1]
        )
        if np.max(violation) > 1e-10:
            raise RuntimeError("Retargeted posture exceeds exact Boya limits")
        self.last = parameters.copy()
        result = {
            "status": status,
            "evaluations": int(opt.get_numevals()),
            "converged": status in (1, 2, 3, 4),
            "budget_exhausted": status in (5, 6),
        }
        if self.free_root:
            result["root_parameters"] = parameters[self.root_parameters].tolist()
        return parameters[self.finger_parameters].copy(), result


def kinematics_audit(adapter, geometry, *, samples=128, seed=0, tolerance_m=1e-4):
    rng = np.random.default_rng(seed)
    poses = np.vstack(
        (
            geometry.neutral,
            geometry.limits.T,
            rng.uniform(geometry.limits[:, 0], geometry.limits[:, 1], (samples, 16)),
        )
    )
    errors, joint_error, mimic_error = [], 0.0, 0.0
    joint_error = float(np.max(np.abs(adapter.limits - geometry.limits)))
    for posture in poses:
        errors.append(np.linalg.norm(adapter.forward(posture) - geometry.forward(posture), axis=1))
        qpos = adapter.robot_qpos(posture)
        for child, parent in MIMIC_JOINTS:
            mimic_error = max(
                mimic_error,
                abs(
                    float(
                        qpos[adapter.robot.get_joint_index(child)]
                        - qpos[adapter.robot.get_joint_index(parent)]
                    )
                ),
            )
    maximum = float(np.max(errors))
    return {
        "poses": len(poses),
        "landmarks": 21,
        "max_landmark_error_m": maximum,
        "joint_limit_error_rad": joint_error,
        "mimic_error_rad": mimic_error,
        "tolerance_m": tolerance_m,
        "passed": maximum < tolerance_m and joint_error < 1e-10 and mimic_error < 1e-12,
    }


def dependency_versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("dex-retargeting", "pin", "nlopt", "numpy", "torch", "mujoco")
    }


def sample_dexycb(root, *, clips_per_subject=5, frames_per_clip=25, seed=0, subjects=(7, 8, 9, 10)):
    """Deterministic object-diverse right-hand clips, one camera per sequence.

    Split whole subjects before fitting anything. The default is the frozen
    pilot: subjects 07/08 fit, 09 validation, 10 held-out test. An explicit
    subject tuple uses the same rule, so 01–08 are fit and 09/10 stay put.
    These are project splits, not a split published by the paper. Evenly sample
    valid frames within each clip; report original frame indices so a
    subsampled replay cannot be mistaken for real-time control.
    """
    import yaml

    subjects = tuple(int(number) for number in subjects)
    if clips_per_subject < 1 or frames_per_clip < 2:
        raise ValueError("Positive clip count and at least two frames per clip required")
    if not subjects or any(number < 1 or number > 10 for number in subjects):
        raise ValueError("DexYCB subject numbers must lie in 1..10")
    root = Path(root).resolve()
    rng = np.random.default_rng(seed)
    records, values, clips, rejected = [], [], [], []
    for number in subjects:
        matches = sorted(root.glob(f"*subject-{number:02}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one extracted subject-{number:02} in {root}")
        subject = matches[0]
        candidates = []
        for meta_path in sorted(subject.glob("*/meta.yml")):
            meta = yaml.safe_load(meta_path.read_text())
            if meta.get("mano_sides") != ["right"]:
                continue
            candidates.append((meta_path.parent, meta["ycb_ids"][meta["ycb_grasp_ind"]]))
        candidates = [candidates[i] for i in rng.permutation(len(candidates))]
        chosen, seen = [], set()
        # Prefer distinct manipulated objects; deterministic fallback if needed.
        for distinct in (True, False):
            for sequence, object_id in candidates:
                if len(chosen) >= clips_per_subject:
                    break
                if sequence in chosen or (distinct and object_id in seen):
                    continue
                cameras = sorted(
                    p for p in sequence.iterdir() if p.is_dir() and any(p.glob("labels_*.npz"))
                )
                if not cameras:
                    continue
                camera = cameras[0]
                valid = []
                for label in sorted(camera.glob("labels_*.npz")):
                    try:
                        joints = load_dexycb_joints(label)
                        hand_frame(joints)
                        segments = np.concatenate(
                            [
                                np.linalg.norm(np.diff(joints[list(ids)], axis=0), axis=1)
                                for ids in DEXYCB_FINGERS.values()
                            ]
                        )
                        if segments.min() < 0.005 or segments.max() > 0.10:
                            raise ValueError(
                                "Human segment outside 5-100 mm: units/annotation check"
                            )
                    except ValueError as exc:
                        rejected.append({"label": str(label.relative_to(root)), "reason": str(exc)})
                        continue
                    valid.append((label, joints))
                if len(valid) < frames_per_clip:
                    continue
                selected = np.linspace(0, len(valid) - 1, frames_per_clip).astype(int)
                split = "fit" if number < 9 else "validation" if number == 9 else "test"
                clip = str(sequence.relative_to(root))
                for selected_index in selected:
                    label, joints = valid[selected_index]
                    records.append(
                        {
                            "label": str(label.relative_to(root)),
                            "sha256": sha256(label),
                            "clip": clip,
                            "subject": subject.name,
                            "split": split,
                            "object_id": int(object_id),
                            "camera": camera.name,
                            "frame": int(label.stem.split("_")[-1]),
                        }
                    )
                    values.append(joints)
                clips.append(
                    {
                        "clip": clip,
                        "split": split,
                        "object_id": int(object_id),
                        "camera": camera.name,
                        "valid_frames": len(valid),
                        "selected_frames": len(selected),
                    }
                )
                chosen.append(sequence)
                seen.add(object_id)
        if len(chosen) != clips_per_subject:
            raise ValueError(f"Insufficient right-hand clips for {subject.name}")
    return (
        records,
        np.array(values),
        {
            "clips": clips,
            "rejected_annotations": rejected,
            "seed": seed,
            "subjects": list(subjects),
            "one_camera_per_clip": True,
            "paper_split": False,
        },
    )
