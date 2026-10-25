"""Explicit reset acceptance; these tolerances are reconstruction choices."""

from dataclasses import dataclass

import numpy as np


def spawn_clearance(task):
    value = float(task.get("spawn_clearance", 0.001))
    if not np.isfinite(value) or value < 0:
        raise ValueError("Spawn clearance must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class Settling:
    mode: str
    minimum: float
    maximum: float
    hold: float
    linear_speed: float
    angular_speed: float
    position_tolerance: float = 0.0
    rotation_tolerance: float = 0.0

    @classmethod
    def from_task(cls, task):
        mode = task.get("settle_mode", "fixed")
        minimum = float(task["settle_seconds"])
        if mode == "fixed":
            if not np.isfinite(minimum) or minimum < 0:
                raise ValueError("Invalid fixed settling duration")
            return cls(mode, minimum, minimum, 0, 0, 0)
        if mode == "pose_window_v1":
            maximum, hold, position, rotation = [
                float(task[key])
                for key in (
                    "settle_max_seconds",
                    "settle_pose_window_seconds",
                    "settle_position_tolerance",
                    "settle_rotation_tolerance",
                )
            ]
            if (
                not np.isfinite([minimum, maximum, hold, position, rotation]).all()
                or minimum < 0
                or min(maximum, hold, position, rotation) <= 0
                or maximum < max(minimum, hold)
                or rotation > np.pi
            ):
                raise ValueError("Invalid pose-window reset acceptance settings")
            return cls(mode, minimum, maximum, hold, 0, 0, position, rotation)
        if mode != "stationary_v1":
            raise ValueError("Unknown reset settling mode")
        values = [
            float(task[key])
            for key in (
                "settle_max_seconds",
                "settle_hold_seconds",
                "settle_linear_speed",
                "settle_angular_speed",
            )
        ]
        maximum, hold, linear, angular = values
        if (
            not np.isfinite([minimum, *values]).all()
            or minimum < 0
            or min(values) <= 0
            or maximum < max(minimum, hold)
        ):
            raise ValueError("Invalid stationary reset acceptance settings")
        return cls(mode, minimum, maximum, hold, linear, angular)


def within_pose_window(pose, reference, settings):
    """NumPy/Torch predicate relative to a fixed window start, including q/-q.

    A failed sample starts a new window; no endpoint-only comparison or
    measured-velocity gate is used. Quaternions are WXYZ in both task backends.
    """
    delta = pose[..., :3] - reference[..., :3]
    q, r = pose[..., 3:7], reference[..., 3:7]
    q_norm, r_norm = (q * q).sum(-1), (r * r).sum(-1)
    q = q / ((q_norm + 1e-30) ** 0.5)[..., None]
    r = r / ((r_norm + 1e-30) ** 0.5)[..., None]
    sign = 1 - 2 * ((q * r).sum(-1) < 0)
    chord = q * sign[..., None] - r
    return (
        ((delta * delta).sum(-1) <= settings.position_tolerance**2)
        & ((chord * chord).sum(-1) <= (2 * np.sin(settings.rotation_tolerance / 4)) ** 2)
        & (q_norm > 0)
        & (r_norm > 0)
    )


class ResetNotSettledError(RuntimeError):
    """A reset failed; no policy step may use the unaccepted initial state."""

    def __init__(self, message, *, failures=None):
        super().__init__(message)
        self.failures = failures
