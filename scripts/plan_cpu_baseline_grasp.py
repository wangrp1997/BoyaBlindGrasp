"""Fit object-specific Boya pregrasp targets using CPU collision geometry.

A small local geometric baseline, inspired by planned-pose execution in DGB;
this is not the BODex optimizer, a force-closure certificate or a learned policy.
Planning uses a separate data instance and never changes the live rollout state.
"""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS


def plan_grasp(env, profile):
    model = env.model
    data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    palm = env.index.palm_site
    mujoco.mj_kinematics(model, data)
    origin = data.site_xpos[palm].copy()
    rotation = data.site_xmat[palm].reshape(3, 3).copy()
    actual_object = env.data.xpos[env.index.object_body].copy()
    table = model.geom("table").id
    table_top = float(model.geom_pos[table, 2] + model.geom_size[table, 2])
    obj_geom = model.geom("object_geom").id
    hand = [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in env.index.contact_bodies
            and model.geom_contype[g] != 0]
    distal = []
    for finger in ("th", "ff", "mf", "rf", "lf"):
        body = model.body(finger + "distal").id
        distal.append(next(g for g in hand if model.geom_bodyid[g] == body))
    excluded = {int(value) for value in model.exclude_signature}
    self_pairs = []
    for i, ga in enumerate(hand):
        for gb in hand[i + 1:]:
            a, b = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
            wa, wb = int(model.body_weldid[a]), int(model.body_weldid[b])
            if wa == wb or model.body_parentid[wa] == wb or model.body_parentid[wb] == wa:
                continue
            if (min(a, b) << 16 | max(a, b)) in excluded:
                continue
            self_pairs.append((ga, gb))
    meshes = {}
    for geom in hand:
        mesh = int(model.geom_dataid[geom])
        if mesh >= 0:
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            meshes[geom] = np.asarray(model.mesh_vert[start:start + count], dtype=float)
    pairs = [(int(model.joint(c).qposadr[0]), int(model.joint(p).qposadr[0]))
             for c, p in MIMIC_JOINTS]
    prior = np.array([profile["grasp_fingers"][n] for n in FINGER_JOINTS])
    initial_offset = np.array([0, 0.045, 0.10])
    initial = np.r_[initial_offset, prior]
    low = np.r_[[-0.035, 0.015, 0.055], env.index.finger_limits[:, 0] + 1e-5]
    high = np.r_[[0.035, 0.10, 0.16], env.index.finger_limits[:, 1] - 1e-5]
    initial = np.clip(initial, low + 1e-5, high - 1e-5)
    endpoint = np.zeros(6)

    def apply(value):
        data.qpos[env.index.finger_qpos] = value[3:]
        for child, parent in pairs:
            data.qpos[child] = data.qpos[parent]
        data.qpos[env.index.object_qpos:env.index.object_qpos + 3] = origin + rotation @ value[:3]
        mujoco.mj_kinematics(model, data)

    def residual(value):
        apply(value)
        distances, normal_penalty = [], []
        for k, geom in enumerate(distal):
            distance = mujoco.mj_geomDistance(model, data, obj_geom, geom, 0.5, endpoint)
            distances.append(distance - 0.0008)
            direction = endpoint[:3] - endpoint[3:]
            if distance < 0:
                direction *= -1
            direction /= max(np.linalg.norm(direction), 1e-9)
            body = int(model.geom_bodyid[geom])
            normal = data.xmat[body].reshape(3, 3) @ np.array([0, -1 if k == 0 else 1, 0])
            normal_penalty.append(0.015 * max(0, 0.5 - np.dot(normal, direction)))
        penetration = []
        table_penalty = []
        desired_palm = actual_object - rotation @ value[:3]
        shift = desired_palm - origin
        for geom in hand:
            distance = mujoco.mj_geomDistance(model, data, obj_geom, geom, 0.5, None)
            penetration.append(5 * max(0, -distance - 0.0003))
            if geom in meshes:
                z = (meshes[geom] @ data.geom_xmat[geom].reshape(3, 3)[2]
                     + data.geom_xpos[geom, 2] + shift[2])
                bottom = float(z.min())
            else:
                bottom = data.geom_xpos[geom, 2] + shift[2] - model.geom_rbound[geom]
            table_penalty.append(3 * max(0, table_top + 0.002 - bottom))
        self_collision = [10 * max(0, 0.0002 - mujoco.mj_geomDistance(
            model, data, a, b, 0.01, None)) for a, b in self_pairs]
        return np.r_[distances, normal_penalty, penetration, table_penalty, self_collision,
                     0.001 * (value[3:] - prior), 0.05 * (value[:3] - initial_offset)]

    solution = least_squares(residual, initial, bounds=(low, high),
                             x_scale=np.r_[[0.03, 0.03, 0.04], np.ones(16)],
                             diff_step=1e-4, max_nfev=250, ftol=1e-7, xtol=1e-7, gtol=1e-7)
    apply(solution.x)
    gaps = [float(mujoco.mj_geomDistance(model, data, obj_geom, geom, 0.5, None))
            for geom in distal]
    all_gaps = [float(mujoco.mj_geomDistance(model, data, obj_geom, geom, 0.5, None))
                for geom in hand]
    self_gaps = [float(mujoco.mj_geomDistance(model, data, a, b, 0.01, None))
                 for a, b in self_pairs]
    fingers = dict(zip(FINGER_JOINTS, solution.x[3:].tolist(), strict=True))
    return {
        "method": "local CPU geometric least-squares; no force-closure guarantee",
        "converged": bool(solution.success), "evaluations": int(solution.nfev),
        "cost": float(solution.cost), "object_in_palm": solution.x[:3].tolist(),
        "grasp_fingers": fingers, "distal_distances_mm": [d * 1000 for d in gaps],
        "minimum_hand_object_distance_mm": min(all_gaps) * 1000,
        "minimum_nonexcluded_self_distance_mm": min(self_gaps, default=0) * 1000,
        "nonexcluded_self_pairs": len(self_pairs),
    }
