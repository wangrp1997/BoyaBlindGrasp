"""Legacy diagnostic interface to the complete active-piece grasp geometry.

Preserves the fixed-rotation/scripted baseline API. Object-specific fingers are
privileged diagnostics, never inputs or labels for the blind learned policy.
"""

import numpy as np

from boya_blind_grasp.grasp_planning import GraspGeometry
from boya_blind_grasp.robot import FINGER_JOINTS


def plan_grasp(env, profile):
    geometry = GraspGeometry(env)
    template = np.array([profile["grasp_fingers"][n] for n in FINGER_JOINTS])
    result = geometry.fit(geometry.rotation, template, np.array([0., .045, .10]),
                          max_evaluations=250)
    return {
        **result,
        "method": "all active convex pieces; scratch-data geometric fit; no force closure",
        "grasp_fingers": dict(zip(FINGER_JOINTS, result["fingers"], strict=True)),
        "distal_distances_mm": result["distal_gaps_mm"],
        "minimum_hand_object_distance_mm": result["minimum_hand_object_gap_mm"],
        "minimum_nonexcluded_self_distance_mm": result["minimum_nonexcluded_self_gap_mm"],
    }
