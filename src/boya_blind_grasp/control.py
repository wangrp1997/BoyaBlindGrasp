"""Paper Eq. (4), reversible score FSM, and 8-joint palm DLS control."""

from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np


class Phase(str, Enum):
    REACH = "reach"
    LIFT = "lift"


@dataclass
class GraspFSM:
    # Engineering defaults: the paper does not publish these threshold values.
    low: float = 0.35
    high: float = 0.65
    phase: Phase = Phase.REACH

    def __post_init__(self):
        if not 0 <= self.low < self.high <= 1:
            raise ValueError("Expected 0 <= low < high <= 1")

    def update(self, score: float) -> Phase:
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Grasp score must be finite and in [0, 1]")
        if score < self.low:
            self.phase = Phase.REACH
        elif score > self.high:
            self.phase = Phase.LIFT
        return self.phase


class VelocityTarget:
    """Integrate from the previous command, even when measured motion is blocked.

    Uses qdot_{k-1} to advance qcmd_k, then computes qdot_k (paper Eq. 4).
    reset() is the only operation that initializes qcmd from measured q.
    """

    def __init__(self, q, max_speed=1.5, slowdown_distance=0.15):
        if max_speed <= 0 or slowdown_distance <= 0:
            raise ValueError("Speed and slowdown distance must be positive")
        self.q = np.asarray(q, dtype=float).copy()
        self.velocity = np.zeros_like(self.q)
        self.max_speed = max_speed
        self.distance = slowdown_distance

    def step(self, target, dt):
        target = np.asarray(target, dtype=float)
        if target.shape != self.q.shape or not np.all(np.isfinite(target)) or dt <= 0:
            raise ValueError("Invalid target or timestep")
        self.q += self.velocity * dt
        self.velocity = self.max_speed * np.clip((target - self.q) / self.distance, -1, 1)
        return self.q.copy()


class PalmController:
    """DLS uses UR6 + FAJ3/FAJ1; finger columns never enter the Jacobian.

    Position/velocity limits and null-space home preference are implemented.
    Collision-constrained QP and hardware transport remain future work.
    """

    def __init__(self, model, index, home, damping=0.05):
        self.model, self.index = model, index
        self.home = np.asarray(home, dtype=float).copy()
        self.damping = damping
        joints = [int(model.dof_jntid[d]) for d in index.palm_dofs]
        self.limits = model.jnt_range[joints].copy()
        self.speed = np.array([1.0] * 6 + [0.5, 0.5])  # rad/s; engineering default.

    def velocity(self, data, target_position, target_rotation):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        mujoco.mj_jacSite(self.model, data, jacp, jacr, self.index.palm_site)
        jac = np.vstack((jacp, jacr))[:, self.index.palm_dofs]
        position = data.site_xpos[self.index.palm_site]
        rotation = data.site_xmat[self.index.palm_site].reshape(3, 3)
        # SO(3) log in world coordinates, including rotations near pi.
        error_rotation = np.asarray(target_rotation) @ rotation.T
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, error_rotation.ravel())
        if quat[0] < 0:
            quat *= -1
        norm = np.linalg.norm(quat[1:])
        angle_error = quat[1:] * (2 * np.arctan2(norm, quat[0]) / max(norm, 1e-12))
        linear = 3 * (np.asarray(target_position) - position)
        linear *= min(1, 0.15 / max(np.linalg.norm(linear), 1e-12))
        angular = 3 * angle_error
        angular *= min(1, 0.6 / max(np.linalg.norm(angular), 1e-12))
        inverse = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(6), np.eye(6))
        null = np.eye(8) - inverse @ jac
        velocity = inverse @ np.r_[linear, angular]
        velocity += null @ (0.2 * (self.home - data.qpos[self.index.palm_qpos]))
        return np.clip(velocity, -self.speed, self.speed)

    def command(self, data, previous, position, rotation, dt):
        q = previous + self.velocity(data, position, rotation) * dt
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])
