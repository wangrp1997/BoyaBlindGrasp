"""Versioned normal-contact profiles; reconstruction choices, not hardware data."""

import numpy as np


def normal_contact_profile(simulation):
    mode = simulation.get("normal_contact_profile", "geom_defaults")
    if mode not in ("geom_defaults", "reference_rigid_v1"):
        raise ValueError("Unknown normal contact profile")
    return mode


def configure_normal_contacts(model, simulation):
    if normal_contact_profile(simulation) == "geom_defaults":
        return None
    collision = (model.geom_contype | model.geom_conaffinity) != 0
    model.geom_solref[collision] = [0.005, 1.0]
    model.geom_solimp[collision, :3] = [0.5, 0.99, 0.0001]
    return {
        "mode": "reference_rigid_v1",
        "normal_solref": [0.005, 1.0],
        "normal_solimp_first_three": [0.5, 0.99, 0.0001],
        "colliders": int(np.count_nonzero(collision)),
        "source": "DexGraspBench d9ea6cf282de1f463c20fa54b4f68d7025bad40e hand_util.py:107",
        "adaptation": "apply reference hand normal-contact values to all active rigid colliders",
        "physical_calibration": False,
    }
