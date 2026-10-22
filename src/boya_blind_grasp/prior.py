"""Retarget DexYCB 3D hand postures to Boya kinematics before fitting PCA.

This is an explicit robot adaptation. Human/robot bone lengths are matched per
finger, so no MANO joint angles or a different robot's PCA basis are reused.
The authors do not publish their retargeting objective, PCA rank or data subset.
"""

import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np

from .datasets import sha256
from .env import BlindGraspEnv
from .observations import PosturePrior
from .robot import FINGER_JOINTS, MIMIC_JOINTS
from .surfaces import InnerSurfaces

DEXYCB_FINGERS = {
    "th": (1, 2, 3, 4),
    "ff": (5, 6, 7, 8),
    "mf": (9, 10, 11, 12),
    "rf": (13, 14, 15, 16),
    "lf": (17, 18, 19, 20),
}


def hand_frame(joints):
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (21, 3) or not np.all(np.isfinite(joints)):
        raise ValueError("Expected finite DexYCB joint_3d [21,3]")
    x = joints[17] - joints[5]
    x /= max(np.linalg.norm(x), 1e-15)
    z = joints[9] - joints[0]
    z -= x * (z @ x)
    z /= max(np.linalg.norm(z), 1e-15)
    y = np.cross(z, x)
    rotation = np.column_stack((x, y, z))
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("Degenerate human palm frame")
    return (joints - joints[0]) @ rotation


class BoyaRetargeter:
    def __init__(self):
        env = BlindGraspEnv()
        self.model, self.data, self.index = env.model, env.data, env.index
        self.neutral = env.open_pose.copy()
        self.rotation = self.data.site_xmat[self.index.palm_site].reshape(3, 3).copy()
        self.origin = self.data.site_xpos[self.index.palm_site].copy()
        surfaces = InnerSurfaces(self.model, self.data, self.index)
        self.points = []
        self.mcp = []
        self.lengths = []
        for finger in DEXYCB_FINGERS:
            bodies = [
                self.model.body(finger + part).id for part in ("proximal", "middle", "distal")
            ]
            positions = [self.rotation.T @ (self.data.xpos[body] - self.origin) for body in bodies]
            distal = bodies[-1]
            surface = next(value for value in surfaces.surfaces.values() if value.body == distal)
            direction = self.data.xpos[distal] - self.data.xpos[bodies[-2]]
            local = self.data.xmat[distal].reshape(3, 3).T @ direction
            local /= np.linalg.norm(local)
            projection = surface.vertices @ local
            tip = surface.vertices[projection >= projection.max() - 0.001].mean(axis=0)
            positions.append(
                self.rotation.T
                @ (
                    self.data.xpos[distal]
                    + self.data.xmat[distal].reshape(3, 3) @ tip
                    - self.origin
                )
            )
            self.mcp.append(positions[0])
            self.lengths.append(np.linalg.norm(np.diff(np.array(positions), axis=0), axis=1))
            self.points.extend(((bodies[1], np.zeros(3)), (distal, np.zeros(3)), (distal, tip)))
        self.mcp, self.lengths = np.array(self.mcp), np.array(self.lengths)
        self.mimic_dofs = []
        for child, parent in MIMIC_JOINTS:
            self.mimic_dofs.append((self.model.joint(child).dofadr[0], FINGER_JOINTS.index(parent)))

    def targets(self, joints):
        local = hand_frame(joints)
        goals = []
        for i, indices in enumerate(DEXYCB_FINGERS.values()):
            directions = np.diff(local[list(indices)], axis=0)
            lengths = np.linalg.norm(directions, axis=1, keepdims=True)
            if np.min(lengths) < 1e-12:
                raise ValueError("Missing or collapsed human finger joints")
            segments = directions / lengths * self.lengths[i, :, None]
            goals.extend(self.mcp[i] + np.cumsum(segments, axis=0))
        return np.array(goals)

    def forward(self, posture, *, jacobian=False):
        self.data.qpos[self.index.finger_qpos] = posture
        for child, parent in MIMIC_JOINTS:
            self.data.qpos[self.model.joint(child).qposadr] = self.data.qpos[
                self.model.joint(parent).qposadr
            ]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        positions, derivatives = [], []
        for body, offset in self.points:
            point = self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ offset
            positions.append(self.rotation.T @ (point - self.origin))
            if jacobian:
                jacp = np.zeros((3, self.model.nv))
                mujoco.mj_jac(self.model, self.data, jacp, None, point, body)
                reduced = jacp[:, self.index.finger_dofs].copy()
                for child, parent_column in self.mimic_dofs:
                    reduced[:, parent_column] += jacp[:, child]
                derivatives.append(self.rotation.T @ reduced)
        return np.array(positions), np.array(derivatives).reshape(-1, 16) if jacobian else None

    def solve(self, joints, *, iterations=60, regularization=0.001):
        target = self.targets(joints)
        posture = self.neutral.copy()
        initial, _ = self.forward(posture)
        initial_error = float(np.sqrt(np.mean((initial - target) ** 2)))
        for _ in range(iterations):
            position, jac = self.forward(posture, jacobian=True)
            error = (position - target).ravel() * 100
            jac = jac * 100
            gradient = jac.T @ error + regularization * (posture - self.neutral)
            delta = np.linalg.solve(jac.T @ jac + (regularization + 1e-5) * np.eye(16), gradient)
            candidate = np.clip(
                posture - np.clip(delta, -0.2, 0.2),
                self.index.finger_limits[:, 0],
                self.index.finger_limits[:, 1],
            )
            if np.max(np.abs(candidate - posture)) < 1e-6:
                break
            posture = candidate
        final, _ = self.forward(posture)
        return posture, {
            "initial_rms_m": initial_error,
            "final_rms_m": float(np.sqrt(np.mean((final - target) ** 2))),
        }


def fit_prior(postures, metadata, rank, output):
    if not 1 <= rank < 16:
        raise ValueError("A low-dimensional Boya PCA prior requires rank in [1,15]")
    if metadata.get("hand") != "Boya V3.2 right" or not metadata.get("retargeted"):
        raise ValueError("Only explicitly Boya-retargeted postures can define this prior")
    if metadata.get("source_dataset") != "DexYCB":
        raise ValueError("Paper prior requires DexYCB provenance")
    if metadata.get("joint_names") != list(FINGER_JOINTS):
        raise ValueError("Retargeted joint order differs from policy fingers")
    prior = PosturePrior.fit(postures, rank, beta=0.5)
    metadata = {
        **metadata,
        "samples": len(postures),
        "rank": rank,
        "beta": 0.5,
        "rank_source": "engineering choice; original paper rank unpublished",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, mean=prior.mean, basis=prior.basis, metadata=json.dumps(metadata))
    return prior


def load_dexycb_joints(label):
    """Reject missing DexYCB joints before any hand-frame normalization.

    A -1 sentinel is finite, so a finiteness check alone cannot validate the
    downloaded annotations. Keep this dataset convention out of hand_frame,
    which must remain invariant to arbitrary rigid motion and units.
    """
    with np.load(label, allow_pickle=False) as archive:
        joints = np.asarray(archive["joint_3d"], dtype=float)
    if joints.shape != (1, 21, 3) or not np.all(np.isfinite(joints)):
        raise ValueError("Expected one finite DexYCB hand with joint_3d [1,21,3]")
    if np.any(np.all(joints[0] == -1, axis=1)):
        raise ValueError("Missing DexYCB joint_3d annotation (-1 sentinel)")
    return joints[0]


def retarget_dataset(root, output, *, stride=30, maximum=10000):
    root, output = Path(root).resolve(), Path(output)
    if stride < 1 or maximum < 17:
        raise ValueError("Positive stride and at least 17 samples required")
    retargeter = BoyaRetargeter()
    postures, records, rejected = [], [], 0
    chosen_camera = {}
    labels = sorted(root.rglob("labels_*.npz"))
    if not labels:
        raise FileNotFoundError("No real DexYCB labels_*.npz files found")
    for counter, label in enumerate(labels):
        sequence = label.parent.parent
        camera = chosen_camera.setdefault(sequence, label.parent.name)
        if label.parent.name != camera or counter % stride:
            continue
        meta = sequence / "meta.yml"
        if not meta.is_file():
            raise FileNotFoundError(meta)
        # Read only the simple side field; never deserialize dataset YAML objects.
        side = re.search(r"mano_sides:\s*(?:\n\s*-\s*|\[\s*['\"]?)(right|left)", meta.read_text())
        if side is None:
            raise ValueError(f"Cannot determine hand side from {meta}")
        if side.group(1) != "right":
            continue
        try:
            joints = load_dexycb_joints(label)
            posture, error = retargeter.solve(joints)
        except ValueError:
            rejected += 1
            continue
        postures.append(posture)
        records.append({"label": str(label.relative_to(root)), "sha256": sha256(label), **error})
        if len(postures) >= maximum:
            break
    if len(postures) < 17:
        raise ValueError("Insufficient valid right-hand DexYCB samples; no placeholder PCA written")
    metadata = {
        "source_dataset": "DexYCB",
        "source": "https://dex-ycb.github.io/",
        "hand": "Boya V3.2 right",
        "retargeted": True,
        "joint_names": list(FINGER_JOINTS),
        "stride": stride,
        "samples": len(postures),
        "rejected": rejected,
        "method": "palm-frame bone-normalized Cartesian DLS with Boya mimic chain rule",
        "retargeting_source": "robot adaptation; author objective unpublished",
        "camera_policy": "first camera per sequence; right hands only",
        "source_records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "boya_postures.npy", np.array(postures), allow_pickle=False)
    (output / "retargeting.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    retarget = sub.add_parser("retarget")
    retarget.add_argument("--data-root", type=Path, required=True)
    retarget.add_argument("--output", type=Path, required=True)
    retarget.add_argument("--stride", type=int, default=30)
    retarget.add_argument("--max-samples", type=int, default=10000)
    fit = sub.add_parser("fit")
    fit.add_argument("--postures", type=Path, required=True)
    fit.add_argument("--metadata", type=Path, required=True)
    fit.add_argument("--rank", type=int, required=True)
    fit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "retarget":
        metadata = retarget_dataset(
            args.data_root, args.output, stride=args.stride, maximum=args.max_samples
        )
        print(
            json.dumps({key: value for key, value in metadata.items() if key != "source_records"})
        )
    else:
        postures = np.load(args.postures, allow_pickle=False)
        metadata = json.loads(args.metadata.read_text())
        metadata["postures_sha256"] = sha256(args.postures)
        metadata["retargeting_metadata_sha256"] = sha256(args.metadata)
        # Keep the deployable artifact small; full per-sample audit stays alongside it.
        metadata.pop("source_records", None)
        fit_prior(postures, metadata, args.rank, args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "sha256": sha256(args.output),
                    "samples": len(postures),
                    "rank": args.rank,
                }
            )
        )


if __name__ == "__main__":
    main()
