"""Versioned normal-contact profiles; reconstruction choices, not hardware data."""

import mujoco
import numpy as np


def normal_contact_profile(simulation):
    mode = simulation.get("normal_contact_profile", "geom_defaults")
    if mode not in ("geom_defaults", "reference_rigid_v1", "discrete_resolved_v1"):
        raise ValueError("Unknown normal contact profile")
    return mode


def configure_normal_contacts(model, simulation):
    mode = normal_contact_profile(simulation)
    if mode == "geom_defaults":
        return None
    if (mode == "discrete_resolved_v1"
            and model.opt.integrator != mujoco.mjtIntegrator.mjINT_DISCRETE):
        raise ValueError("Resolved normal contact requires the discrete integrator")
    timeconst = model.opt.timestep if mode == "discrete_resolved_v1" else 0.005
    collision = (model.geom_contype | model.geom_conaffinity) != 0
    model.geom_solref[collision] = [timeconst, 1.0]
    model.geom_solimp[collision, :3] = [0.5, 0.99, 0.0001]
    return {
        "mode": mode,
        "normal_solref": [timeconst, 1.0],
        "normal_solimp_first_three": [0.5, 0.99, 0.0001],
        "colliders": int(np.count_nonzero(collision)),
        "source": ("DexGraspBench d9ea6cf282de1f463c20fa54b4f68d7025bad40e hand_util.py:107"
                   if mode == "reference_rigid_v1" else
                   "MuJoCo discrete refsafe resolved spring, computation/index.html#integrators"),
        "adaptation": ("apply reference hand normal-contact values to all active rigid colliders"
                       if mode == "reference_rigid_v1" else
                       "timeconst=physics_dt, ratio=1; reference impedance; no drive edits"),
        "physical_calibration": False,
    }
