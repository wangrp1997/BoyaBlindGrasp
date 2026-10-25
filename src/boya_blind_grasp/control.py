"""Paper Eq. (4), reversible score FSM, and 8-joint palm DLS control."""

from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np


def velocity_reference_correction(model, data, actuators, qpos, dofs, velocity):
    """Complete Eq. 5 for unit-gear position servos, including force saturation.

    MuJoCo position actuators supply Kp(qcmd-q)-Kd*qdot. Add only the difference
    between the saturated full PD force and the existing saturated servo force.
    ctrl remains the real position command used in the student's tracking error.
    """
    gain, bias = model.actuator_gainprm[actuators], model.actuator_biasprm[actuators]
    low = np.where(
        model.actuator_forcelimited[actuators], model.actuator_forcerange[actuators, 0], -np.inf
    )
    high = np.where(
        model.actuator_forcelimited[actuators], model.actuator_forcerange[actuators, 1], np.inf
    )
    command = np.clip(
        data.ctrl[actuators],
        np.where(
            model.actuator_ctrllimited[actuators], model.actuator_ctrlrange[actuators, 0], -np.inf
        ),
        np.where(
            model.actuator_ctrllimited[actuators], model.actuator_ctrlrange[actuators, 1], np.inf
        ),
    )
    servo = (
        gain[:, 0] * command
        + bias[:, 0]
        + bias[:, 1] * data.qpos[qpos]
        + bias[:, 2] * data.qvel[dofs]
    )
    desired = servo - bias[:, 2] * np.asarray(velocity)
    data.qfrc_applied[dofs] = np.clip(desired, low, high) - np.clip(servo, low, high)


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


def saturated_dls(jacobian, twist, reference, lower, upper, damping=0.05):
    """Reallocate saturated axes, retaining damped least squares on free axes.

    Three solves handle the two additional Boya wrists without a stateful active
    set. Final clipping guarantees feasibility even if more axes saturate; this
    is not a globally optimal box QP or a collision-avoidance controller.
    """
    free = np.ones(jacobian.shape[1], dtype=bool)
    fixed = np.zeros(jacobian.shape[1])
    regularizer = damping**2 * np.eye(jacobian.shape[0])
    for _ in range(3):
        available = jacobian * free
        center = fixed + free * reference
        velocity = center + available.T @ np.linalg.solve(
            available @ available.T + regularizer, twist - jacobian @ center
        )
        clipped = np.clip(velocity, lower, upper)
        saturated = (velocity < lower) | (velocity > upper)
        if not np.any(saturated):
            break
        fixed = np.where(saturated, clipped, fixed)
        free &= ~saturated
    return clipped


class PalmController:
    """DLS uses UR6 + FAJ3/FAJ1; finger columns never enter the Jacobian.

    Saturated axes are reallocated; position/velocity limits and home preference
    are implemented.
    Collision-constrained QP and hardware transport remain future work.
    """

    def __init__(self, model, index, home, damping=0.05, *, reference="measured"):
        if reference not in ("measured", "command", "bounded", "command_margin"):
            raise ValueError("Unknown palm IK reference")
        self.model, self.index = model, index
        self.home = np.asarray(home, dtype=float).copy()
        self.damping = damping
        self.ik_reference = reference
        self.planner = mujoco.MjData(model) if reference in ("command", "command_margin") else None
        self.arm_tracking_limits = None
        if reference == "bounded":
            actuators = index.palm_act[:6]
            kp = model.actuator_gainprm[actuators, 0]
            if not np.all(model.actuator_forcelimited[actuators]) or np.any(kp <= 0):
                raise ValueError("Bounded palm IK requires finite UR servo force limits and gains")
            # Limit the latent position-error effort on UR6 to its existing
            # actuator force range. Keep wrists and intentional finger errors.
            self.arm_tracking_limits = model.actuator_forcerange[actuators] / kp[:, None]
        joints = [int(model.dof_jntid[d]) for d in index.palm_dofs]
        self.limits = model.jnt_range[joints].copy()
        self.speed = np.array([1.0] * 6 + [0.5, 0.5])  # rad/s; engineering default.
        self.command_limits = self.limits.copy()
        if reference == "command_margin":
            # Do not ask the weak wrist servos to track targets inside the
            # already-active numerical stop. This reserves the existing margin
            # in commands only; physical ranges and stop parameters stay intact.
            margin = model.jnt_margin[joints[-2:]]
            self.command_limits[-2:, 0] += margin
            self.command_limits[-2:, 1] -= margin

    def velocity(self, data, target_position, target_rotation, *, command=None, dt=None):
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
        lower, upper = -self.speed, self.speed
        if command is not None:
            if dt is None or dt <= 0:
                raise ValueError("Positive dt required for command position limits")
            lower = np.maximum(lower, (self.limits[:, 0] - command) / dt)
            upper = np.minimum(upper, (self.limits[:, 1] - command) / dt)
            if self.ik_reference == "command_margin":
                # Recover at the allowed rate if a diagnostic starts outside
                # the command band but inside the unchanged hardware range.
                lower = np.clip(
                    (self.command_limits[:, 0] - command) / dt, -self.speed, self.speed
                )
                upper = np.clip(
                    (self.command_limits[:, 1] - command) / dt, -self.speed, self.speed
                )
            if self.arm_tracking_limits is not None:
                measured = data.qpos[self.index.palm_qpos[:6]]
                tracking = (measured[:, None] + self.arm_tracking_limits - command[:6, None]) / dt
                arm_lower, arm_upper = lower[:6].copy(), upper[:6].copy()
                lower[:6] = np.clip(tracking[:, 0], arm_lower, arm_upper)
                upper[:6] = np.clip(tracking[:, 1], arm_lower, arm_upper)
        reference = 0.2 * (self.home - data.qpos[self.index.palm_qpos])
        return saturated_dls(jac, np.r_[linear, angular], reference, lower, upper, self.damping)

    def command(self, data, previous, position, rotation, dt):
        if self.planner is not None:
            # Engineering candidate, not an author-published arm implementation:
            # evaluate and integrate DLS in one virtual command configuration.
            # Actual integration state and the hand's contact error are untouched.
            self.planner.qpos[:] = data.qpos
            self.planner.qpos[self.index.palm_qpos] = previous
            mujoco.mj_kinematics(self.model, self.planner)
            mujoco.mj_comPos(self.model, self.planner)
            data = self.planner
        velocity = self.velocity(data, position, rotation, command=previous, dt=dt)
        return np.clip(previous + velocity * dt, self.limits[:, 0], self.limits[:, 1])
