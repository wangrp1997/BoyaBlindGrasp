"""Optional Boya offline objective terms, separate from paper policy/runtime.

The collision term uses the existing MuJoCo convex contact proxies and exclusions.
Original triangles remain an independent audit. Terms are never described as
the authors' unpublished retargeting implementation or calibrated hardware.
"""

import mujoco
import numpy as np

from .retargeting import BoyaHandGeometry, DexBoyaRetargeter
from .robot import FINGER_JOINTS, MIMIC_JOINTS


class HandCollisionPenalty:
    """Squared negative contact distances, with the mimic-chain gradient.

    At an active contact the distance derivative is n dot (J_b - J_a).
    Nonadjacent eligible pairs come from the unchanged robot collision model.
    One mj_geomDistance witness query per active geom pair contributes. This
    avoids differentiating the perturbed contacts of the MULTICCD manifold.
    Feature switches remain nonsmooth; tests use poses away from such switches.
    """

    def __init__(self, geometry):
        self.geometry = geometry
        self.hand = set(geometry.index.contact_bodies)
        self.followers = [
            (FINGER_JOINTS.index(parent), geometry.model.joint(child).dofadr[0])
            for child, parent in MIMIC_JOINTS
        ]

    def point_jacobian(self, position, body):
        geometry = self.geometry
        jacobian = np.zeros((3, geometry.model.nv))
        mujoco.mj_jac(geometry.model, geometry.data, jacobian, None, position, body)
        independent = jacobian[:, geometry.index.finger_dofs].copy()
        for parent, child_dof in self.followers:
            independent[:, parent] += jacobian[:, child_dof]
        return independent

    def evaluate(self, posture, *, gradient=True):
        geometry = self.geometry
        geometry.forward(posture)
        mujoco.mj_collision(geometry.model, geometry.data)
        selected = set()
        for contact in geometry.data.contact:
            a, b = [int(geometry.model.geom_bodyid[g]) for g in contact.geom]
            if a not in self.hand or b not in self.hand or contact.dist >= 0:
                continue
            selected.add(tuple(sorted(int(g) for g in contact.geom)))
        value, derivative = 0.0, np.zeros(16)
        for geom_a, geom_b in sorted(selected):
            segment = np.zeros(6)
            distance = mujoco.mj_geomDistance(
                geometry.model, geometry.data, geom_a, geom_b, 0.01, segment
            )
            if distance >= -1e-12:
                continue
            value += distance**2
            if gradient:
                normal = (segment[3:] - segment[:3]) / distance
                a, b = [int(geometry.model.geom_bodyid[g]) for g in (geom_a, geom_b)]
                distance_jacobian = normal @ (
                    self.point_jacobian(segment[3:], b) - self.point_jacobian(segment[:3], a)
                )
                derivative += 2 * distance * distance_jacobian
        return float(value), derivative


class RefinedRetargeter(DexBoyaRetargeter):
    """Any upstream mode plus the same consistent, optional extra losses."""

    def __init__(
        self, mode, urdf_path, *, collision_weight=0.0, continuity_weight=0.0, free_root=True
    ):
        weights = np.array([collision_weight, continuity_weight], dtype=float)
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Offline objective weights must be finite and nonnegative")
        super().__init__(mode, urdf_path, free_root=free_root, function_tolerance=1e-12)
        self.collision_weight, self.continuity_weight = weights
        self.collision = HandCollisionPenalty(BoyaHandGeometry()) if collision_weight else None

    def objective(self, targets):
        base = super().objective(targets)
        previous = self.last[self.finger_parameters].copy()

        def augmented(parameters, gradient):
            value = base(parameters, gradient)
            fingers = parameters[self.finger_parameters]
            if self.continuity_weight:
                difference = fingers - previous
                value += self.continuity_weight * np.mean(difference**2)
                if gradient.size:
                    gradient[self.finger_parameters] += 2 * self.continuity_weight / 16 * difference
            if self.collision is not None:
                cost, derivative = self.collision.evaluate(fingers, gradient=bool(gradient.size))
                value += self.collision_weight * cost
                if gradient.size:
                    gradient[self.finger_parameters] += self.collision_weight * derivative
            return float(value)

        return augmented


class RefinedPositionRetargeter(RefinedRetargeter):
    """Preserve the original Position-only experiment interface and defaults."""

    def __init__(self, urdf_path, *, collision_weight=0.0, continuity_weight=0.0):
        super().__init__(
            "position",
            urdf_path,
            collision_weight=collision_weight,
            continuity_weight=continuity_weight,
        )
