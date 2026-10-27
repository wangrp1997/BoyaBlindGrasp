"""Opt-in, uncalibrated finger voltage servo with native motor back EMF.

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

    @classmethod
    def from_config(cls, config):
        settings = config.get("finger_drive", {})
        result = cls(**settings)
        if result.mode not in ("position_v1", "voltage_motor_v1"):
            raise ValueError("Unknown finger drive mode")
        values = (result.no_load_speed, result.stall_torque, result.torque_limit,
                  result.voltage_fraction, result.position_gain)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Finger drive parameters must be finite and positive")
        if result.voltage_fraction >= 1:
            raise ValueError("Candidate voltage fraction must be below nominal saturation")
        return result

    @property
    def enabled(self):
        return self.mode == "voltage_motor_v1"

    def metadata(self):
        return ({**asdict(self), "calibrated_hardware_model": False,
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
            replacement = ET.Element(
                "dcmotor", name=name, joint=name, ctrllimited="true",
                ctrlrange=f"{-self.voltage_fraction} {self.voltage_fraction}",
                nominal=f"1 {self.stall_torque} {self.no_load_speed}",
                saturation=f"{self.torque_limit} 0 0",
            )
            actuators.insert(position, replacement)

    def voltage(self, command, actual, velocity, gain_multiplier=1.0):
        # K/R = stall_torque at normalized nominal voltage 1. The command
        # velocity feedforward does not cancel measured-velocity back EMF.
        request = (self.position_gain * gain_multiplier * (command - actual)
                   / self.stall_torque + velocity / self.no_load_speed)
        return np.clip(request, -self.voltage_fraction, self.voltage_fraction)
