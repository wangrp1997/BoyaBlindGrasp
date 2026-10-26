"""Explicit failure termination followed by an ordinary new-episode reset.

No mid-episode rescue teleports. Reachability uses a conservative geometric
outer bound: being inside it does not certify IK or collision-free access.
Missing configuration preserves the historical time-limit-only task.
"""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class FailureEnd:
    mode: str = "time_limit_only"
    persistence_seconds: float = .168
    below_table_clearance: float = .02
    reach_clearance: float = .02

    @classmethod
    def from_task(cls, task):
        value = cls(task.get("failure_end_mode", "time_limit_only"),
                    task.get("failure_persistence_seconds", .168),
                    task.get("failure_below_table_clearance", .02),
                    task.get("failure_reach_clearance", .02))
        if value.mode not in ("time_limit_only", "failure_reset_v1"):
            raise ValueError("Unknown episode failure end mode")
        parameters = (value.persistence_seconds, value.below_table_clearance,
                      value.reach_clearance)
        if not np.isfinite(parameters).all() or min(parameters) < 0:
            raise ValueError("Failure thresholds must be finite and nonnegative")
        return value

    @property
    def enabled(self):
        return self.mode == "failure_reset_v1"

    def metadata(self):
        if not self.enabled:
            return None
        return {"failure_end": {
            **asdict(self),
            "fallen": ("object touches floor or entire bounding sphere below tabletop "
                       "minus clearance"),
            "unreachable": "object beyond conservative robot-contact reach plus object radius",
            "reset": "terminate then ordinary new episode; never assisted continuation",
            "source": "independent reset-efficiency adaptation; author rule unpublished",
        }}


@dataclass
class FailureRegion:
    base: np.ndarray
    contact_reach: float
    table_top: float
    object_radii: np.ndarray

    @classmethod
    def from_bank(cls, bank):
        model, index = bank.model, bank.index
        base = model.body("base_link").id
        if model.body_jntnum[base]:
            raise ValueError("Reach bound requires a fixed base")
        reach = 0.
        for geom, body in enumerate(model.geom_bodyid):
            body = int(body)
            if body not in index.contact_bodies or model.geom_contype[geom] == 0:
                continue
            distance = np.linalg.norm(model.geom_pos[geom]) + model.geom_rbound[geom]
            while body != base:
                if body == 0:
                    raise ValueError("Hand geometry is not attached to the fixed UR base")
                if model.body_jntnum[body]:
                    adr = int(model.body_jntadr[body])
                    for joint in range(adr, adr + int(model.body_jntnum[body])):
                        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                            raise ValueError("Reach bound requires the audited revolute chain")
                        distance += 2 * np.linalg.norm(model.jnt_pos[joint])
                distance += np.linalg.norm(model.body_pos[body])
                body = int(model.body_parentid[body])
            reach = max(reach, float(distance))
        if reach <= 0:
            raise ValueError("No contact geometry for conservative reach bound")
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        table = model.geom("table").id
        radii = []
        for i, variant in enumerate(bank.variants):
            radius = np.linalg.norm(variant.vertices, axis=1).max()
            if bank.proxies:
                radius = max(radius, np.linalg.norm(bank.proxies.support_vertices[i], axis=1).max())
            radii.append(float(radius))
        return cls(data.xpos[base].copy(), reach,
                   float(model.geom_pos[table, 2] + model.geom_size[table, 2]),
                   np.asarray(radii))

    def classify_numpy(self, position, radius, settings, floor_contact=False):
        fallen = position[..., 2] + radius < self.table_top - settings.below_table_clearance
        fallen = np.logical_or(fallen, floor_contact)
        unreachable = (np.linalg.norm(position - self.base, axis=-1)
                       > self.contact_reach + radius + settings.reach_clearance)
        return np.where(fallen, 1, np.where(unreachable, 2, 0))

    def classify_torch(self, position, radius, settings, floor_contact=False):
        import torch

        fallen = position[..., 2] + radius < self.table_top - settings.below_table_clearance
        fallen = fallen | floor_contact
        unreachable = (torch.linalg.vector_norm(position - position.new_tensor(self.base), dim=-1)
                       > self.contact_reach + radius + settings.reach_clearance)
        return torch.where(fallen, 1, torch.where(unreachable, 2, 0))


REASONS = {0: "none", 1: "fallen", 2: "unreachable"}
