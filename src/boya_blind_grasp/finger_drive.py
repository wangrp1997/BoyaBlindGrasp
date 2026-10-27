"""Opt-in, uncalibrated finger drives and bounded discrete velocity feedback.

The legacy position drives remain the default. This candidate preserves the
paper's persistent position commands; it changes their low-level realization.
ROS speed declarations are not measured no-load motor specifications.
"""

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

import numpy as np

from .robot import FINGER_JOINTS


@dataclass(frozen=True)
class FingerDrive:
    mode: str = "position_v1"
    no_load_speed: float = 3.14
    stall_torque: float = 10.0
    torque_limit: float = 10.0
    voltage_fraction: float = 0.95
    position_gain: float = 10.0
    velocity_gain: float = 3.0
    speed_limit: float = 3.14
    torque_reserve_fraction: float = 0.001
    training_acceptance: str = ""

    @classmethod
    def from_config(cls, config):
        settings = config.get("finger_drive", {})
        result = cls(**settings)
        if result.mode not in (
            "position_v1", "voltage_motor_v1", "implicit_velocity_v1", "bounded_velocity_v1",
            "limited_velocity_v1", "limited_velocity_v2",
        ):
            raise ValueError("Unknown finger drive mode")
        values = (result.no_load_speed, result.stall_torque, result.torque_limit,
                  result.voltage_fraction, result.position_gain,
                  result.velocity_gain, result.speed_limit)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Finger drive parameters must be finite and positive")
        if result.voltage_fraction >= 1:
            raise ValueError("Candidate voltage fraction must be below nominal saturation")
        if not 0 < result.torque_reserve_fraction < 1:
            raise ValueError("Finger torque reserve fraction must lie between zero and one")
        if result.training_acceptance:
            expected = cls(mode="limited_velocity_v2", training_acceptance="load_release_hold_v1")
            if result != expected:
                raise ValueError(
                    "Finger drive training acceptance requires the audited "
                    "limited_velocity_v2 load_release_hold_v1 parameters"
                )
        return result

    @property
    def training_approved(self):
        """Simulation training admission, independent of hardware calibration."""
        return self.training_acceptance == "load_release_hold_v1"

    @property
    def enabled(self):
        return self.mode != "position_v1"

    @property
    def voltage_motor(self):
        return self.mode == "voltage_motor_v1"

    @property
    def implicit_velocity(self):
        return self.mode in ("implicit_velocity_v1", "bounded_velocity_v1")

    @property
    def bounded_velocity(self):
        return self.mode == "bounded_velocity_v1"

    @property
    def limited_velocity(self):
        return self.mode in ("limited_velocity_v1", "limited_velocity_v2")

    def metadata(self):
        if self.limited_velocity:
            return {"mode": self.mode, "position_gain": self.position_gain,
                    "velocity_gain": self.velocity_gain, "speed_limit": self.speed_limit,
                    "torque_limit": self.torque_limit,
                    "torque_reserve_fraction": self.torque_reserve_fraction,
                    "calibrated_hardware_model": False, "training_approved": self.training_approved,
                    **({"training_acceptance": self.training_acceptance}
                       if self.training_acceptance else {}),
                    "parameter_source": "engineering velocity servo; legacy position gain/torque",
                    "saturation": "per_joint_secant_gain_v1",
                    **({"native_input": "velocity"} if self.mode == "limited_velocity_v2"
                       else {}),
                    "velocity_request_limit": (
                        "software_speed_limit" if self.mode == "limited_velocity_v2"
                        else "minimum_task_speed_and_software_limit"
                    )}
        if self.implicit_velocity:
            return {"mode": self.mode, "position_gain": self.position_gain,
                    "velocity_gain": self.velocity_gain, "speed_limit": self.speed_limit,
                    "torque_limit": self.torque_limit, "calibrated_hardware_model": False,
                    "training_approved": False,
                    "parameter_source": "engineering velocity servo; legacy position gain/torque",
                    "prediction": "robot_mass_only_v1",
                    **({"normal_drive": "native_velocity_feedback",
                        "saturated_drive": "predictive_force_v1"}
                       if self.bounded_velocity else {}),
                    "saturation": "uniform_torque_scaling_v1",
                    "velocity_request_limit": "minimum_task_speed_and_software_limit"}
        values = asdict(self)
        values.pop("training_acceptance")
        values.pop("velocity_gain")
        values.pop("speed_limit")
        values.pop("torque_reserve_fraction")
        return ({**values, "calibrated_hardware_model": False,
                 "training_approved": False,
                 "parameter_source": "provisional ROS speed / legacy model torque and gain"}
                if self.enabled else None)

    def configure_xml(self, robot):
        if not self.enabled:
            return
        actuators = robot.find("actuator")
        for name in FINGER_JOINTS:
            old = actuators.find(f"*[@name='{name}']")
            if old is None or old.get("joint") != name:
                raise ValueError(f"Missing finger drive: {name}")
            position = list(actuators).index(old)
            actuators.remove(old)
            # Nominal voltage 1 is a normalization, not a Boya voltage claim.
            if self.voltage_motor:
                replacement = ET.Element(
                    "dcmotor", name=name, joint=name, ctrllimited="true",
                    ctrlrange=f"{-self.voltage_fraction} {self.voltage_fraction}",
                    nominal=f"1 {self.stall_torque} {self.no_load_speed}",
                    saturation=f"{self.torque_limit} 0 0",
                )
            elif self.mode == "limited_velocity_v2":
                replacement = ET.Element(
                    "velocity", name=name, joint=name, kv=str(self.velocity_gain),
                    ctrllimited="true", ctrlrange=f"{-self.speed_limit} {self.speed_limit}",
                    forcelimited="true", forcerange=f"{-self.torque_limit} {self.torque_limit}",
                )
            elif self.bounded_velocity or self.limited_velocity:
                bounds = f"{-self.torque_limit} {self.torque_limit}"
                replacement = ET.Element(
                    "general", name=name, joint=name, ctrllimited="true", ctrlrange=bounds,
                    forcelimited="true", forcerange=bounds, biastype="affine",
                    gainprm="1", biasprm=f"0 0 {-self.velocity_gain}",
                )
            else:
                bounds = f"{-self.torque_limit} {self.torque_limit}"
                replacement = ET.Element(
                    "motor", name=name, joint=name, ctrllimited="true", ctrlrange=bounds,
                    forcelimited="true", forcerange=bounds,
                )
            actuators.insert(position, replacement)

    def voltage(self, command, actual, velocity, gain_multiplier=1.0):
        # K/R = stall_torque at normalized nominal voltage 1. The command
        # velocity feedforward does not cancel measured-velocity back EMF.
        request = (self.position_gain * gain_multiplier * (command - actual)
                   / self.stall_torque + velocity / self.no_load_speed)
        return np.clip(request, -self.voltage_fraction, self.voltage_fraction)

    def velocity_request(self, command, actual, velocity, task_speed):
        limit = (self.speed_limit if self.mode == "limited_velocity_v2"
                 else np.minimum(task_speed, self.speed_limit))
        request = velocity + self.position_gain / self.velocity_gain * (command - actual)
        return np.clip(request, -limit, limit)

    def velocity_control(self, mass, dofs, actual, actual_velocity, command,
                         command_velocity, task_speed, gain_multiplier, dt):
        request = self.velocity_request(command, actual, command_velocity, task_speed)
        damping = self.velocity_gain * gain_multiplier
        raw = damping * (request - actual_velocity)
        saturated = np.max(abs(raw)) >= self.torque_limit * (1 - 1e-6)
        if self.bounded_velocity and not saturated:
            # Native implicit feedback participates in the contact solve. This
            # retains steady loaded effort, which a free-motion predictor loses.
            return damping * request, np.full(len(dofs), -damping)
        torque = implicit_velocity_torque(
            mass, dofs, actual_velocity, request, damping, dt, self.torque_limit
        )
        return torque, np.zeros(len(dofs))

    def limited_velocity_control(self, request, actual_velocity, gain_multiplier=1.0):
        """Hold a bounded secant gain during the native implicit velocity solve.

        At the observed velocity, B_eff*(v_request-v) lies strictly inside the
        force range. Unlike a clipped high-gain force, this retains implicit
        velocity feedback in the contact solve, including under load. The small
        force reserve prevents floating-point rounding onto the clamp boundary.
        """
        damping = self.velocity_gain * gain_multiplier
        force_budget = self.torque_limit * (1 - self.torque_reserve_fraction)
        effective = np.minimum(damping, force_budget / np.maximum(abs(request-actual_velocity),
                                                                   1e-30))
        return effective * request, -effective


def implicit_velocity_torque(mass, dofs, actual_velocity, requested_velocity,
                             damping, dt, torque_limit):
    """Predict a coupled robot's motor response before applying bounded torque.

    Solve (M + h S' B S) a = S' B (v_request - S v), then tau =
    B(v_request - S v - h S a). Other forces are not used as controller inputs.
    Uniform scaling keeps the calculated braking direction when a bound is hit.
    This controls force; no integrated position or velocity state is overwritten.
    """
    damping = np.broadcast_to(damping, (len(dofs),))
    metric = mass.copy()
    metric[dofs, dofs] += dt * damping
    rhs = np.zeros(len(mass))
    rhs[dofs] = damping * (requested_velocity - actual_velocity)
    acceleration = np.linalg.solve(metric, rhs)
    # Equivalent to rhs - h B a, without subtracting two nearly equal forces
    # on very light fingers. This form also improves CPU/float32 GPU agreement.
    torque = mass[dofs] @ acceleration
    scale = min(1.0, float(torque_limit) / max(float(np.max(abs(torque))), 1e-30))
    return torque * scale
