"""Ideal three-axis distal contact resultants, expressed in each tip's frame.

This is an observation adapter, not an added physical sensor or actuator. All
contacts on a distal link contribute, including table and self contact. No object
identity, contact location, or privileged pose is passed to the student. The
simulated resultants are not a calibration of the real fingertip transducers.
"""

import mujoco
import numpy as np
import torch

FINGERTIPS = ("th", "ff", "mf", "rf", "lf")
FORCE_SCALE_N = 10.0


def tip_indices(model):
    bodies = np.array([model.body(name + "distal").id for name in FINGERTIPS])
    sites = np.array([model.site(name + "tip_frame").id for name in FINGERTIPS])
    lookup = np.full(model.nbody, -1, dtype=np.int32)
    lookup[bodies] = np.arange(5)
    return lookup, sites


def cpu_fingertip_force(model, data):
    """Read solver forces in N without advancing or forwarding the simulation."""
    lookup, sites = tip_indices(model)
    force = np.zeros((5, 3))
    spatial = np.zeros(6)
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, contact_id, spatial)
        # mj_contactForce is force:torque on geom[1], in the contact frame.
        world_force = contact.frame.reshape(3, 3).T @ spatial[:3]
        for side, geom in enumerate(contact.geom):
            if geom < 0:
                continue
            tip = lookup[model.geom_bodyid[geom]]
            if tip >= 0:
                rotation = data.site_xmat[sites[tip]].reshape(3, 3)
                force[tip] += (2 * side - 1) * (rotation.T @ world_force)
    return force.astype(np.float32)


class DeviceFingertipForce:
    def __init__(self, physics):
        import warp as wp

        from .fingertip_force_device import sum_tip_forces

        self.physics, self.kernel = physics, sum_tip_forces
        lookup, sites = tip_indices(physics.cpu_model)
        self.lookup = wp.array(lookup, dtype=int, device=physics.device)
        self.sites = wp.array(sites.astype(np.int32), dtype=int, device=physics.device)
        capacity = physics.data.contact.dist.shape[0]
        self.ids = wp.array(np.arange(capacity, dtype=np.int32), device=physics.device)
        self.spatial = wp.zeros(capacity, dtype=wp.spatial_vector, device=physics.device)
        self.force = wp.zeros((physics.worlds, 5), dtype=wp.vec3, device=physics.device)

    def read(self):
        import warp as wp

        p, d = self.physics, self.physics.data
        self.force.zero_()
        p.mw.contact_force(p.model, d, self.ids, True, self.spatial)
        wp.launch(self.kernel, dim=self.ids.shape[0], device=p.device, inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, p.model.geom_bodyid,
            self.lookup, self.sites, d.site_xmat, self.spatial, self.force,
        ])
        return wp.to_torch(self.force)


def observation_contract(mode, force_scale_n=FORCE_SCALE_N):
    if mode not in ("proprio", "fingertip_force", "force_only"):
        raise ValueError("Unknown student observation mode")
    if not np.isfinite(force_scale_n) or force_scale_n <= 0:
        raise ValueError("Positive finite force scale required")
    return {
        "version": 1, "mode": mode,
        "input_size": {"proprio": 160, "fingertip_force": 235, "force_only": 75}[mode],
        "history_frames": 5, "finger_joints": 16, "actions": 17,
        "layout": ("force_history[5,5,3]" if mode == "force_only" else
                   "q_history[5,16], q_minus_qcmd_history[5,16]"
                   + (", force_history[5,5,3]" if mode == "fingertip_force" else "")),
        "force": ({
            "fingers": list(FINGERTIPS), "axes": ["x", "y", "z"],
            "frame": "each named fingertip site local frame", "units_before_scaling": "N",
            "scale_n": float(force_scale_n), "normalization": "divide by scale; no clipping",
            "source": "native solver contact resultant on each complete distal link",
            "contacts": "all contacts, including table and self; no object filter",
            "sampling": "latest policy-boundary solved state, every 84 ms",
            "noise": "none; ideal simulated contact force, not calibrated hardware",
        } if mode != "proprio" else None),
    }


class StudentObservations:
    """Preserve the original task observations and add one explicit student key."""

    def __init__(self, env, mode, *, force_scale_n=FORCE_SCALE_N):
        self.env = env
        self.contract = observation_contract(mode, force_scale_n)
        self.force_sensor = None
        self.force_history = torch.zeros((env.worlds, 5, 15), device=env.device)
        self.force_n = torch.zeros((env.worlds, 5, 3), device=env.device)
        if mode != "proprio" and hasattr(env, "physics"):
            self.force_sensor = DeviceFingertipForce(env.physics)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def read_force(self):
        if self.contract["mode"] == "proprio":
            return self.force_n
        if self.force_sensor is not None:
            result = self.force_sensor.read()
        else:
            result = torch.as_tensor(np.stack([
                cpu_fingertip_force(e.model, e.data) for e in self.env.envs
            ]), device=self.device)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("Non-finite fingertip force")
        self.force_n.copy_(result)
        return self.force_n

    def augment(self, observation):
        if self.contract["mode"] == "force_only":
            return {**observation, "student_policy": self.force_history.flatten(1)}
        feature = observation["student"]
        if feature.shape != (self.worlds, 160):
            raise ValueError("Expected unchanged original 160-dimensional proprioception")
        if self.contract["mode"] == "fingertip_force":
            feature = torch.cat((feature, self.force_history.flatten(1)), -1)
        return {**observation, "student_policy": feature}

    def reset(self, mask=None, **kwargs):
        result = self.env.reset(mask, **kwargs)
        if mask is None:
            mask = torch.ones(self.worlds, dtype=torch.bool, device=self.device)
        current = self.read_force().flatten(1) / (
            self.contract["force"]["scale_n"] if self.contract["force"] else 1.0)
        self.force_history[mask] = current[mask, None, :]
        return self.augment(result)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.contract["mode"] != "proprio":
            current = self.read_force().flatten(1) / self.contract["force"]["scale_n"]
            self.force_history.copy_(torch.roll(self.force_history, -1, dims=1))
            self.force_history[:, -1] = current
        return self.augment(observation), reward, terminated, truncated, info

    def observations(self):
        return self.augment(self.env.observations())
