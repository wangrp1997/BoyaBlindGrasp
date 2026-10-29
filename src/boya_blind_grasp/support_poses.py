"""Versioned, mesh-bound table support orientations and online pose sampling."""

import json
from pathlib import Path

import numpy as np

from .datasets import sha256
from .robot import repository_root

POSE_POOL_MODE = "verified_support_pose_pool_v1"


def spawn_orientation(task):
    mode = task.get("spawn_orientation", "mesh_frame")
    if mode not in ("mesh_frame", "verified_support_pose_v1", POSE_POOL_MODE):
        raise ValueError("Unknown object spawn orientation mode")
    if mode != "mesh_frame" and not task.get("support_pose_catalog"):
        raise ValueError("Verified support poses require a support_pose_catalog")
    if mode == POSE_POOL_MODE:
        if task.get("settle_mode") != "pose_window_v1":
            raise ValueError("Support pose pool requires strict pose-window settling")
        attempts = task.get("support_pose_max_attempts", 4)
        if type(attempts) is not int or not 1 <= attempts <= 16:
            raise ValueError("Support pose attempts must be an integer in [1,16]")
        if task.get("support_pose_sampling", "uniform_modes_v1") != "uniform_modes_v1":
            raise ValueError("Unknown support pose sampling mode")
    return mode


def reset_pose_attempts(task, explicit_pose=None):
    if task.get("spawn_orientation") == POSE_POOL_MODE and explicit_pose is None:
        return task.get("support_pose_max_attempts", 4)
    return 1


def load_support_poses(task, variants, collision_proxy_digest=None):
    mode = spawn_orientation(task)
    if mode == "mesh_frame":
        return None, None
    path = Path(task["support_pose_catalog"])
    if not path.is_absolute():
        path = repository_root() / path
    catalog = json.loads(path.read_text())
    if catalog.get("mode") != mode or catalog.get("object_frame") != "mesh_com_v1":
        raise ValueError("Support pose catalog mode does not match task")
    proxy_digest = catalog.get("collision_proxy_manifest_sha256")
    if proxy_digest is not None and proxy_digest != collision_proxy_digest:
        raise ValueError("Support pose collision proxy hash mismatch")
    entries = {}
    for row in catalog["entries"]:
        key = row["object_id"], float(row["scale"])
        if key in entries:
            raise ValueError("Duplicate support pose catalog entry")
        entries[key] = row
    quaternions = []
    for variant in variants:
        key = variant.object_id, variant.scale
        if key not in entries:
            raise ValueError(f"Missing support pose for {key}")
        row = entries[key]
        if row.get("source_mesh_sha256") != variant.source_sha256:
            raise ValueError(f"Support pose mesh hash mismatch for {key}")
        center = np.asarray(row.get("source_frame_center", []), dtype=float)
        if (center.shape != (3,)
                or not np.allclose(center, variant.source_center, atol=1e-9, rtol=0)):
            raise ValueError(f"Support pose coordinate frame mismatch for {key}")
        poses = row.get("poses", []) if mode == POSE_POOL_MODE else [row]
        if not isinstance(poses, list) or not 1 <= len(poses) <= 64:
            raise ValueError(f"Support pose pool must have 1-64 poses for {key}")
        group = []
        for item in poses:
            pose = np.asarray(item["pose_wxyz"], dtype=float)
            if (pose.shape != (7,) or not np.isfinite(pose).all()
                    or np.linalg.norm(pose[3:]) < 1e-12):
                raise ValueError(f"Invalid support pose quaternion for {key}")
            group.append(pose[3:] / np.linalg.norm(pose[3:]))
        quaternions.append(group if mode == POSE_POOL_MODE else group[0])
    metadata = {
        "spawn_orientation": mode,
        "support_pose_catalog_sha256": sha256(path),
        "support_pose_source": "observed stable simulation poses; author reset unpublished",
    }
    if mode == POSE_POOL_MODE:
        counts = [len(group) for group in quaternions]
        padded = np.zeros((len(counts), max(counts), 4))
        for index, group in enumerate(quaternions):
            padded[index, :len(group)] = group
        metadata.update(
            support_pose_counts=counts,
            support_pose_sampling="uniform_modes_v1",
            support_pose_max_attempts=task.get("support_pose_max_attempts", 4),
            support_pose_production_compatible=catalog.get("production_compatible") is True,
            support_pose_validation_report_sha256=catalog.get("validation_report_sha256"),
        )
        return padded, metadata
    return np.asarray(quaternions), metadata
