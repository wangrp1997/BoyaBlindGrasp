"""CUDA equivalent of the coupled, bounded implicit velocity servo."""

import numpy as np
import torch
import warp as wp


class LimitedFingerMotor:
    def __init__(self, env):
        self.dofs = env.robot_dofs[8:]
        self.velocity_request = torch.zeros_like(env.finger_command)
        self.torque = torch.zeros_like(env.finger_command)

    def apply(self, env):
        drive = env.finger_drive
        limit = (drive.speed_limit if drive.mode == "limited_velocity_v2"
                 else (env.task["finger_speed"] * env.speed_multiplier[:, None]).clamp_max(
                     drive.speed_limit
                 ))
        request = (env.finger_velocity + drive.position_gain / drive.velocity_gain
                   * (env.finger_command - env.qpos[:, env.finger_qpos]))
        self.velocity_request.copy_(request.clamp(-limit, limit))
        error = self.velocity_request - env.qvel[:, self.dofs]
        budget = drive.torque_limit * (1 - drive.torque_reserve_fraction)
        damping = torch.minimum(
            drive.velocity_gain * env.gain_multiplier[:, None],
            budget / error.abs().clamp_min(1e-30),
        )
        if drive.mode == "limited_velocity_v2":
            env.ctrl[:, env.finger_act] = self.velocity_request
            env.model_fields["actuator_gainprm"][:, env.finger_act, 0] = damping
        else:
            env.ctrl[:, env.finger_act] = damping * self.velocity_request
        env.model_fields["actuator_biasprm"][:, env.finger_act, 2] = -damping
        self.torque.copy_(damping * error)


class ImplicitFingerMotor:
    def __init__(self, env):
        # MAGMA's medium-batch LU path synchronizes the device during capture.
        # Select cuSOLVER only in processes explicitly using this drive mode.
        torch.backends.cuda.preferred_linalg_library("cusolver")
        model, data = env.physics.model, env.physics.data
        self.dofs = env.robot_dofs[8:]
        self.ndof = env.index.object_dof
        counts = model.M_rownnz.numpy()
        rows = np.repeat(np.arange(len(counts)), counts)
        cols = model.M_colind.numpy()
        valid = (rows < self.ndof) & (cols < self.ndof)
        self.rows = env.tensor(rows[valid], dtype=torch.long)
        self.cols = env.tensor(cols[valid], dtype=torch.long)
        self.addresses = env.tensor(np.flatnonzero(valid), dtype=torch.long)
        self.packed_mass = wp.to_torch(data.M)
        self.metric = torch.zeros(
            (env.worlds, self.ndof, self.ndof), device=env.device
        )
        self.mass = torch.zeros_like(self.metric)
        self.rhs = torch.zeros((env.worlds, self.ndof), device=env.device)
        self.velocity_request = torch.zeros_like(env.finger_command)
        self.torque = torch.zeros_like(env.finger_command)
        self.saturated = torch.zeros(env.worlds, dtype=torch.bool, device=env.device)

    def apply(self, env):
        drive = env.finger_drive
        limit = (env.task["finger_speed"] * env.speed_multiplier[:, None]).clamp_max(
            drive.speed_limit
        )
        request = (env.finger_velocity + drive.position_gain / drive.velocity_gain
                   * (env.finger_command - env.qpos[:, env.finger_qpos]))
        self.velocity_request.copy_(request.clamp(-limit, limit))
        damping = drive.velocity_gain * env.gain_multiplier[:, None]
        self.mass.zero_()
        values = self.packed_mass[:, self.addresses]
        self.mass[:, self.rows, self.cols] = values
        self.mass[:, self.cols, self.rows] = values
        self.metric.copy_(self.mass)
        self.metric[:, self.dofs, self.dofs] += env.task["physics_dt"] * damping
        self.rhs[:, self.dofs] = damping * (
            self.velocity_request - env.qvel[:, self.dofs]
        )
        acceleration, _ = torch.linalg.solve_ex(
            self.metric, self.rhs.unsqueeze(-1), check_errors=False
        )
        torque = (self.mass[:, self.dofs] @ acceleration).squeeze(-1)
        scale = (drive.torque_limit / torque.abs().amax(-1, keepdim=True).clamp_min(1e-30))
        self.torque.copy_(torque * scale.clamp_max(1.0))
        if drive.bounded_velocity:
            raw = damping * (self.velocity_request - env.qvel[:, self.dofs])
            self.saturated.copy_(raw.abs().amax(-1) >= drive.torque_limit * (1 - 1e-6))
            env.model_fields["actuator_biasprm"][:, env.finger_act, 2] = torch.where(
                self.saturated[:, None], 0.0, -damping
            )
            env.ctrl[:, env.finger_act] = torch.where(
                self.saturated[:, None], self.torque, damping * self.velocity_request
            )
            self.torque.copy_(torch.where(self.saturated[:, None], self.torque, raw))
        else:
            env.ctrl[:, env.finger_act] = self.torque
