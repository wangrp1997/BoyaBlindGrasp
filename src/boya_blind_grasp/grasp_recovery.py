"""Independent arm-side retreat/reacquisition candidate.

Position estimates belong to the arm. Callers must keep them out of a blind
hand's observations. This controller changes targets/engage, never qpos/qvel.
The original training controller is not modified by importing this module.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RetreatReacquire:
    object_anchor: np.ndarray
    offset_world: np.ndarray
    clearance: float = .12
    displacement_threshold: float = .04
    maximum_retries: int = 2
    stage: str = "reach"
    retries: int = 0
    elapsed: float = 0.
    stable: float = 0.
    target: np.ndarray = field(init=False)
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.object_anchor = np.asarray(self.object_anchor, dtype=float).copy()
        self.offset_world = np.asarray(self.offset_world, dtype=float).copy()
        self.target = self.object_anchor - self.offset_world

    def update(self, palm, position, velocity, dt, *, grasp_secured=False, valid=True):
        palm, position, velocity = [np.asarray(v, dtype=float) for v in (palm, position, velocity)]
        if dt <= 0 or not all(np.isfinite(v).all() for v in (palm, position, velocity)):
            raise ValueError("Expected finite estimates and positive control period")
        self.elapsed += dt
        if not valid:
            if self.stage != "blocked":
                self.events.append("object outside supported workspace")
                self.target = palm.copy()
            self.stage = "blocked"
        elif self.stage == "reach":
            moved = np.linalg.norm(position[:2] - self.object_anchor[:2])
            if moved > self.displacement_threshold and not grasp_secured:
                if self.retries >= self.maximum_retries:
                    self.stage, self.target = "blocked", palm.copy()
                    self.events.append("retry budget exhausted")
                else:
                    self.retries += 1
                    self.stage, self.elapsed, self.stable = "retreat", 0., 0.
                    # First move vertically, keeping the horizontal target fixed.
                    # Replanning lateral motion while in contact caused chase-pushing.
                    self.target = palm + [0., 0., self.clearance]
                    self.events.append("retreat before updating lateral target")
        elif self.stage == "retreat":
            if np.linalg.norm(palm - self.target) < .012:
                self.object_anchor = position.copy()
                self.target = position - self.offset_world + [0., 0., self.clearance]
                self.stage, self.elapsed = "align", 0.
                self.events.append("align above reacquired object")
            elif self.elapsed > 4.:
                self.stage, self.target = "blocked", palm.copy()
                self.events.append("retreat timeout")
        elif self.stage == "align":
            if np.linalg.norm(position[:2] - self.object_anchor[:2]) > .02:
                self.object_anchor = position.copy()
                self.target = position - self.offset_world + [0., 0., self.clearance]
                self.stable = 0.
            ready = np.linalg.norm(palm - self.target) < .012 and np.linalg.norm(velocity) < .03
            self.stable = self.stable + dt if ready else 0.
            if self.stable >= .2:
                self.object_anchor = position.copy()
                self.target = position - self.offset_world
                self.stage, self.elapsed = "reach", 0.
                self.events.append("reapproach from clearance")
            elif self.elapsed > 6.:
                self.stage, self.target = "blocked", palm.copy()
                self.events.append("alignment timeout")
        return self.target.copy(), self.stage == "reach"
