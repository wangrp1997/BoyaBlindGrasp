"""Independent CPU grasp-pose diagnostic, never a blind-policy input.

Fit a local hand/object configuration against all active collision pieces, then
check table clearance and 8-axis IK. This is a geometric candidate generator,
not a force-closure certificate or the paper's training-time arm controller.
Only scratch MjData instances are changed by planning.
"""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .robot import MIMIC_JOINTS


def rotation_error(target, actual):
    return Rotation.from_matrix(target @ actual.T).as_rotvec()


def absolute_jacobian(function, value, step):
    """Avoid relative perturbations vanishing at near-zero robot joint angles."""
    base = function(value)
    columns = []
    for i, delta in enumerate(np.broadcast_to(step, value.shape)):
        shifted = value.copy()
        shifted[i] += delta
        columns.append((function(shifted) - base) / delta)
    return np.stack(columns, axis=1)


class GraspGeometry:
    def __init__(self, env):
        self.model, self.index = env.model, env.index
        self.data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.data, self.model, env.data)
        self.initial_qpos = env.data.qpos.copy()
        self.origin = env.data.site_xpos[self.index.palm_site].copy()
        self.rotation = env.data.site_xmat[self.index.palm_site].reshape(3, 3).copy()
        self.object_position = env.data.xpos[self.index.object_body].copy()
        self.object_rotation = env.data.xmat[self.index.object_body].reshape(3, 3).copy()
        self.objects = tuple(g for g in range(self.model.ngeom)
                             if self.model.geom_bodyid[g] == self.index.object_body
                             and self.model.geom_contype[g] != 0)
        if not self.objects:
            raise ValueError("No active object collision geometry")
        self.hand = tuple(g for g in range(self.model.ngeom)
                          if self.model.geom_bodyid[g] in self.index.contact_bodies
                          and self.model.geom_contype[g] != 0)
        self.distal = tuple(next(g for g in self.hand if self.model.geom_bodyid[g]
                                 == self.model.body(f + "distal").id)
                            for f in ("th", "ff", "mf", "rf", "lf"))
        self.mimics = [(int(self.model.joint(c).qposadr[0]),
                        int(self.model.joint(p).qposadr[0])) for c, p in MIMIC_JOINTS]
        self.meshes = {}
        for geom in self.hand:
            mesh = int(self.model.geom_dataid[geom])
            if mesh < 0:
                raise ValueError("Expected audited mesh hand geometry")
            start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            self.meshes[geom] = self.model.mesh_vert[start:start + count].astype(float)
        excluded = set(map(int, self.model.exclude_signature))
        self.self_pairs = []
        for i, a in enumerate(self.hand):
            for b in self.hand[i + 1:]:
                ba, bb = int(self.model.geom_bodyid[a]), int(self.model.geom_bodyid[b])
                wa, wb = int(self.model.body_weldid[ba]), int(self.model.body_weldid[bb])
                if (wa == wb or self.model.body_parentid[wa] == wb
                        or self.model.body_parentid[wb] == wa):
                    continue
                if (min(ba, bb) << 16 | max(ba, bb)) not in excluded:
                    self.self_pairs.append((a, b))
        table = self.model.geom("table").id
        self.table_top = self.model.geom_pos[table, 2] + self.model.geom_size[table, 2]
        self.endpoint = np.empty(6)

    def apply(self, offset, rotation, fingers):
        """Transform the object into the stationary hand frame in scratch data."""
        self.data.qpos[self.index.finger_qpos] = fingers
        for child, parent in self.mimics:
            self.data.qpos[child] = self.data.qpos[parent]
        transform = self.rotation @ rotation.T
        position = self.object_position - rotation @ offset
        address = self.index.object_qpos
        self.data.qpos[address:address + 3] = (
            self.origin + transform @ (self.object_position - position))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (transform @ self.object_rotation).ravel())
        self.data.qpos[address + 3:address + 7] = quat
        mujoco.mj_kinematics(self.model, self.data)
        return position

    def distance(self, hand_geom, *, endpoint=False):
        best, closest = np.inf, None
        # Bounding spheres only reject pieces provably farther than the best
        # exact distance; all potentially closest pieces still use MuJoCo.
        ids = np.asarray(self.objects)
        lower = (np.linalg.norm(self.data.geom_xpos[ids] - self.data.geom_xpos[hand_geom], axis=1)
                 - self.model.geom_rbound[ids] - self.model.geom_rbound[hand_geom])
        for k in np.argsort(lower):
            if lower[k] > best:
                break
            obj = self.objects[k]
            distance = mujoco.mj_geomDistance(self.model, self.data, obj, hand_geom,
                                              1.0, self.endpoint if endpoint else None)
            if distance < best:
                best = float(distance)
                if endpoint:
                    closest = self.endpoint.copy()
        return (best, closest) if endpoint else best

    def clearances(self, position, rotation):
        transform = rotation @ self.rotation.T
        result = []
        for geom, mesh in self.meshes.items():
            vertices = (mesh @ self.data.geom_xmat[geom].reshape(3, 3).T
                        + self.data.geom_xpos[geom])
            world = (vertices - self.origin) @ transform.T + position
            result.append(float(world[:, 2].min() - self.table_top))
        return np.asarray(result)

    def solve_ik(self, position, rotation, fingers, seed=None):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.initial_qpos
        data.qpos[self.index.finger_qpos] = fingers
        for c, p in self.mimics:
            data.qpos[c] = data.qpos[p]
        joints = [int(self.model.dof_jntid[d]) for d in self.index.palm_dofs]
        bounds = self.model.jnt_range[joints].copy()
        bounds[-2:, 0] += self.model.jnt_margin[joints[-2:]]
        bounds[-2:, 1] -= self.model.jnt_margin[joints[-2:]]
        initial = self.initial_qpos[self.index.palm_qpos] if seed is None else seed

        def residual(q):
            data.qpos[self.index.palm_qpos] = q
            mujoco.mj_kinematics(self.model, data)
            actual_rotation = data.site_xmat[self.index.palm_site].reshape(3, 3)
            return np.r_[data.site_xpos[self.index.palm_site] - position,
                         .15 * rotation_error(rotation, actual_rotation)]

        fit = least_squares(residual, np.clip(initial, bounds[:, 0] + 1e-7,
                                             bounds[:, 1] - 1e-7),
                            bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=100,
                            jac=lambda q: absolute_jacobian(residual, q, 1e-5),
                            ftol=1e-8, xtol=1e-8, gtol=1e-8)
        error = residual(fit.x)
        return {"position_error_mm": float(np.linalg.norm(error[:3]) * 1000),
                "rotation_error_deg": float(np.rad2deg(np.linalg.norm(error[3:]) / .15)),
                "q": fit.x.tolist(), "converged": bool(fit.success)}

    def fit(self, rotation, template, offset, max_evaluations=90):
        low = np.r_[[-.10, .005, .045], self.index.finger_limits[:, 0] + 1e-5]
        high = np.r_[[.10, .14, .22], self.index.finger_limits[:, 1] - 1e-5]
        initial = np.clip(np.r_[offset, template], low + 1e-6, high - 1e-6)

        def residual(value):
            position = self.apply(value[:3], rotation, value[3:])
            gaps, normals = [], []
            for i, geom in enumerate(self.distal):
                distance, endpoint = self.distance(geom, endpoint=True)
                gaps.append(distance - .0008)
                direction = endpoint[:3] - endpoint[3:]
                if distance < 0:
                    direction *= -1
                direction /= max(np.linalg.norm(direction), 1e-9)
                body = int(self.model.geom_bodyid[geom])
                normal = (self.data.xmat[body].reshape(3, 3)
                          @ np.array([0., -1. if i == 0 else 1., 0.]))
                normals.append(.015 * max(0., .5 - float(normal @ direction)))
            penetration = [5 * max(0., -.0003 - self.distance(g)) for g in self.hand]
            table = 5 * np.maximum(0., .002 - self.clearances(position, rotation))
            self_collision = [10 * max(0., .0002 - mujoco.mj_geomDistance(
                self.model, self.data, a, b, .05, None)) for a, b in self.self_pairs]
            return np.r_[gaps, normals, penetration, table, self_collision,
                         .001 * (value[3:] - template), .02 * (value[:3] - offset)]

        fit = least_squares(residual, initial, bounds=(low, high),
                            x_scale=np.r_[[.05, .05, .06], np.ones(16)],
                            jac=lambda q: absolute_jacobian(
                                residual, q, np.r_[np.full(3, 1e-4), np.full(16, 1e-3)]),
                            max_nfev=max_evaluations,
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        position = self.apply(fit.x[:3], rotation, fit.x[3:])
        gaps = np.array([self.distance(g) for g in self.distal])
        clearances = self.clearances(position, rotation)
        all_gaps = np.array([self.distance(g) for g in self.hand])
        self_gaps = [float(mujoco.mj_geomDistance(self.model, self.data, a, b, .05, None))
                     for a, b in self.self_pairs]
        ik = self.solve_ik(position, rotation, fit.x[3:])
        feasible = (clearances.min() >= .0005 and all_gaps.min() >= -.001
                    and ik["position_error_mm"] < 3 and ik["rotation_error_deg"] < 2
                    and min(self_gaps, default=0.) >= -.001
                    and gaps[0] < .004 and np.count_nonzero(gaps[1:] < .004) >= 2)
        return {"palm_position": position.tolist(), "palm_rotation": rotation.tolist(),
                "object_in_palm": fit.x[:3].tolist(), "fingers": fit.x[3:].tolist(),
                "cost": float(fit.cost), "evaluations": int(fit.nfev),
                "converged": bool(fit.success), "active_object_pieces": len(self.objects),
                "distal_gaps_mm": (gaps * 1000).tolist(),
                "minimum_hand_object_gap_mm": float(all_gaps.min() * 1000),
                "minimum_table_clearance_mm": float(clearances.min() * 1000),
                "minimum_nonexcluded_self_gap_mm": min(self_gaps, default=0.) * 1000,
                "nonexcluded_self_pairs": len(self.self_pairs),
                "ik": ik, "geometric_candidate": bool(feasible),
                "claim": "local geometric candidate only; dynamics must validate grasp"}
