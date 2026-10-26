"""Explicit arm-controller comparison; the paper training uses an initial estimate.

Tracking uses simulated current positions as a perfect external perception
surrogate. It changes the arm's information, never the blind student's input.
It is an optional experiment, not the published training-time controller.
"""


def arm_reach_mode(task):
    mode = task.get("arm_reach_mode", "initial_estimate")
    if mode not in ("initial_estimate", "tracked_estimate_v1"):
        raise ValueError("Unknown arm reach estimate mode")
    return mode


def arm_reach_metadata(task):
    mode = arm_reach_mode(task)
    if mode == "initial_estimate":
        return None
    return {
        "arm_reach_mode": mode,
        "arm_estimate_source": (
            "simulated current object center; perfect external perception surrogate"
        ),
        "arm_estimate_update": "policy boundaries; finite center above and within table footprint",
        "arm_controller_provenance": "independent tracking comparison; not paper training setup",
    }
