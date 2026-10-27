"""Bounded arm-only contact acquisition and retreat, shared by NumPy/Torch.

This is a Boya adaptation, not the paper's training controller. Geometry,
orientation, hand actions, physics and object states are never modified here.
Contact is privileged external arm sensing and must not enter the blind hand.
"""

from dataclasses import asdict, dataclass

import numpy as np

MODE = "guarded_reacquire_v1"
REACH, CONTACT, RETREAT, ALIGN, BLOCKED = range(5)
STATE_NAMES = (
    "stage",
    "anchor",
    "target",
    "elapsed",
    "stable",
    "retries",
    "contact",
    "engage_allowed",
)


@dataclass(frozen=True)
class RecoverySettings:
    clearance: float = 0.12
    displacement: float = 0.04
    alignment_displacement: float = 0.02
    arrival_tolerance: float = 0.012
    stable_speed: float = 0.03
    stable_seconds: float = 0.20
    retreat_timeout: float = 4.0
    alignment_timeout: float = 6.0
    maximum_retries: int = 2

    @classmethod
    def from_task(cls, task):
        values = {key: task.get("recovery_" + key, value) for key, value in asdict(cls()).items()}
        if not all(np.isfinite(value) and value > 0 for value in values.values()) or not isinstance(
            values["maximum_retries"], int
        ):
            raise ValueError("Expected positive finite recovery settings and integer retries")
        return cls(**values)


def initial_state(position, target):
    """Allocate NumPy reference state; Warp creates matching device buffers."""
    count = len(position)
    return {
        "stage": np.zeros(count, dtype=np.int64),
        "anchor": position.copy(),
        "target": target.copy(),
        "elapsed": np.zeros(count),
        "stable": np.zeros(count),
        "retries": np.zeros(count, dtype=np.int64),
        "contact": np.zeros(count, dtype=np.int32),
        "engage_allowed": np.ones(count, dtype=bool),
    }


def advance(state, palm, position, velocity, offset, valid, lifting, dt, settings):
    """One policy-boundary update; all returned arrays retain batch dimensions.

    The contact flag accumulates *every* physical substep of the previous action.
    Initial contact freezes the previous target, rather than chasing an object
    that may already have moved during that action. Lifting remains score-driven;
    its phase suppresses retreat, without treating score as a grasp certificate.
    """
    if isinstance(palm, np.ndarray):
        where = np.where
    else:
        import torch

        where = torch.where

    def norm(value):
        return (value**2).sum(axis=-1) ** 0.5

    old_stage = state["stage"]
    result = dict(state)

    def put(name, value, mask):
        result[name] = where(mask[:, None] if result[name].ndim == 2 else mask, value, result[name])

    touch = state["contact"] != 0
    moved = norm(position[:, :2] - state["anchor"][:, :2])
    result["elapsed"] = state["elapsed"] + dt
    first_contact = (old_stage == REACH) & touch
    put("stage", CONTACT, first_contact)
    # Neither target nor anchor is refreshed on initial contact.
    free = (old_stage == REACH) & ~touch & valid
    put("anchor", position, free)
    put("target", position - offset, free)
    put("elapsed", 0.0, free)

    acquisition = (old_stage == CONTACT) | first_contact
    retry = (
        ((acquisition & (moved > settings.displacement)) | ((old_stage == ALIGN) & touch))
        & ~lifting
        & valid
    )
    exhausted = retry & (state["retries"] >= settings.maximum_retries)
    begin_retreat = retry & ~exhausted
    vertical = palm * 0.0
    vertical[:, 2] = settings.clearance
    put("target", palm + vertical, begin_retreat)
    put("stage", RETREAT, begin_retreat)
    put("retries", state["retries"] + 1, begin_retreat)
    put("elapsed", 0.0, begin_retreat)
    put("stable", 0.0, begin_retreat)

    # Reach clearance *and* leave contact before any lateral reacquisition.
    at_clearance = (
        (old_stage == RETREAT)
        & ~touch
        & valid
        & (norm(palm - state["target"]) < settings.arrival_tolerance)
    )
    above = position - offset + vertical
    above[:, 2] = where(above[:, 2] > palm[:, 2], above[:, 2], palm[:, 2])
    put("target", above, at_clearance)
    put("anchor", position, at_clearance)
    put("stage", ALIGN, at_clearance)
    put("elapsed", 0.0, at_clearance)
    put("stable", 0.0, at_clearance)

    aligning = (old_stage == ALIGN) & ~touch & valid
    realign = aligning & (moved > settings.alignment_displacement)
    above[:, 2] = where(above[:, 2] > state["target"][:, 2], above[:, 2], state["target"][:, 2])
    put("target", above, realign)
    put("anchor", position, realign)
    ready = (
        aligning
        & ~realign
        & (norm(palm - state["target"]) < settings.arrival_tolerance)
        & (norm(velocity) < settings.stable_speed)
    )
    put("stable", where(ready, state["stable"] + dt, 0.0), old_stage == ALIGN)
    reapproach = ready & (result["stable"] + 1e-7 >= settings.stable_seconds)
    put("stage", REACH, reapproach)
    put("target", position - offset, reapproach)
    put("anchor", position, reapproach)
    put("elapsed", 0.0, reapproach)

    timed_out = (
        (old_stage == RETREAT) & (result["elapsed"] > settings.retreat_timeout) & ~at_clearance
    ) | ((old_stage == ALIGN) & (result["elapsed"] > settings.alignment_timeout) & ~reapproach)
    blocked = exhausted | timed_out | (~valid & ~lifting & (old_stage != BLOCKED))
    put("stage", BLOCKED, blocked)
    put("target", palm, blocked)
    result["engage_allowed"] = (result["stage"] == REACH) | (result["stage"] == CONTACT)
    result["contact"] = state["contact"] * 0
    return result
