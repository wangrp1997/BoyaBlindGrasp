"""Versioned, mesh-bound stable table poses for reconstructed reset preparation."""

import json
from pathlib import Path

import numpy as np

from .datasets import sha256
from .robot import repository_root


def spawn_orientation(task):
    mode = task.get("spawn_orientation", "mesh_frame")
    if mode not in ("mesh_frame", "verified_support_pose_v1"):
        raise ValueError("Unknown object spawn orientation mode")
    if mode != "mesh_frame" and not task.get("support_pose_catalog"):
        raise ValueError("Verified support poses require a support_pose_catalog")
    return mode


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
        pose = np.asarray(row["pose_wxyz"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-12:
            raise ValueError(f"Invalid support pose quaternion for {key}")
        quaternions.append(pose[3:] / np.linalg.norm(pose[3:]))
    return np.asarray(quaternions), {
        "spawn_orientation": mode,
        "support_pose_catalog_sha256": sha256(path),
        "support_pose_source": "observed stable simulation poses; author reset unpublished",
    }
