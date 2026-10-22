"""Deployable observations have no access to the simulator or privileged state."""

import json
from collections import deque

import numpy as np


class JointHistory:
    def __init__(self, joints=16, frames=5):
        if joints < 1 or frames < 1:
            raise ValueError("Positive joints and history length required")
        self.joints, self.frames = joints, frames
        self.positions = deque(maxlen=frames)
        self.errors = deque(maxlen=frames)

    def append(self, measured, command):
        measured, command = np.asarray(measured), np.asarray(command)
        if measured.shape != (self.joints,) or command.shape != (self.joints,):
            raise ValueError("History expects named active finger coordinates only")
        if not np.all(np.isfinite(measured)) or not np.all(np.isfinite(command)):
            raise ValueError("History must be finite")
        self.positions.append(measured.copy())
        self.errors.append((measured - command).copy())

    def reset(self, measured, command):
        self.positions.clear()
        self.errors.clear()
        for _ in range(self.frames):
            self.append(measured, command)

    def observation(self):
        if len(self.positions) != self.frames:
            raise RuntimeError("Reset the history before inference")
        # Eq. 3: all q frames first, then all error frames; oldest to newest.
        return np.concatenate((*self.positions, *self.errors)).astype(np.float32)


class PosturePrior:
    """Eq. 1; requires a basis fitted to Boya-retargeted postures."""

    def __init__(self, mean, basis, beta=0.5):
        self.mean, self.basis = np.asarray(mean), np.asarray(basis)
        if self.mean.shape != (16,) or self.basis.ndim != 2 or self.basis.shape[1] != 16:
            raise ValueError("PCA basis must be [rank, 16] for Boya fingers")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.basis)):
            raise ValueError("PCA parameters must be finite")
        if not 0 <= beta <= 1 or not 0 < self.basis.shape[0] <= 16:
            raise ValueError("Invalid PCA rank or blend")
        if not np.allclose(self.basis @ self.basis.T, np.eye(len(self.basis)), atol=1e-5):
            raise ValueError("PCA rows must be orthonormal")
        self.beta = beta

    @classmethod
    def load(cls, path, beta=0.5):
        from .robot import FINGER_JOINTS

        with np.load(path, allow_pickle=False) as artifact:
            metadata = json.loads(str(artifact["metadata"]))
            if (
                metadata.get("source_dataset") != "DexYCB"
                or metadata.get("hand") != "Boya V3.2 right"
                or metadata.get("joint_names") != list(FINGER_JOINTS)
                or not metadata.get("retargeted")
                or not metadata.get("postures_sha256")
            ):
                raise ValueError("PCA artifact lacks audited DexYCB-to-Boya provenance")
            prior = cls(artifact["mean"].copy(), artifact["basis"].copy(), beta)
        prior.metadata = metadata
        return prior

    @classmethod
    def fit(cls, postures, rank, beta=0.5):
        postures = np.asarray(postures)
        if postures.ndim != 2 or postures.shape[1] != 16 or len(postures) <= rank:
            raise ValueError("Need more retargeted Boya postures than retained components")
        if not isinstance(rank, int) or not 1 <= rank <= 16:
            raise ValueError("PCA rank must be an integer in [1, 16]")
        mean = postures.mean(axis=0)
        _, _, vt = np.linalg.svd(postures - mean, full_matrices=False)
        return cls(mean, vt[:rank], beta)

    def project(self, target):
        target = np.asarray(target)
        projected = (target - self.mean) @ self.basis.T @ self.basis + self.mean
        return (1 - self.beta) * target + self.beta * projected
