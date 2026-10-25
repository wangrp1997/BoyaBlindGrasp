"""Named robot contract; positional SDK masks are never policy joint indices."""

from pathlib import Path

import mujoco
import numpy as np

ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
WRIST_JOINTS = ("FAJ3", "FAJ1")  # ROS command order, not kinematic chain order.
WRIST_LIMIT_TOLERANCE_RAD = float(np.deg2rad(0.5))
FINGER_JOINTS = (
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",
    "FFJ4",
    "FFJ3",
    "FFJ2",
    "MFJ4",
    "MFJ3",
    "MFJ2",
    "RFJ4",
    "RFJ3",
    "RFJ2",
    "LFJ4",
    "LFJ3",
    "LFJ2",
)
PALM_JOINTS = ARM_JOINTS + WRIST_JOINTS
HAND_JOINTS = WRIST_JOINTS + FINGER_JOINTS
MIMIC_JOINTS = tuple((f"{f}J1", f"{f}J2") for f in ("FF", "MF", "RF", "LF"))
HOME = np.array([0, -1.12, -2.07, -3.08, -1.57, 0, 0, 0], dtype=float)


def repository_root() -> Path:
    """This research checkout keeps large model assets outside the Python wheel."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "assets" / "robot.xml").is_file():
        raise FileNotFoundError("Use an editable install from the repository with imported assets")
    return root


class RobotIndex:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.palm_qpos, self.palm_dofs, self.palm_act = self._group(PALM_JOINTS)
        self.finger_qpos, self.finger_dofs, self.finger_act = self._group(FINGER_JOINTS)
        self.hand_qpos, self.hand_dofs, self.hand_act = self._group(HAND_JOINTS)
        self.palm_site = model.site("palm_control").id
        self.object_body = model.body("object").id
        object_joint = model.joint("object_free").id
        self.object_qpos = int(model.jnt_qposadr[object_joint])
        self.object_dof = int(model.jnt_dofadr[object_joint])
        self.finger_limits = model.jnt_range[
            [model.joint(name).id for name in FINGER_JOINTS]
        ].copy()
        # Teacher contact input includes every collision-bearing palm/finger link.
        palm = model.body("palm").id
        bodies = set()
        for geom_body in model.geom_bodyid:
            body = int(geom_body)
            ancestor = body
            while ancestor and ancestor != palm:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor == palm:
                bodies.add(body)
        self.contact_bodies = tuple(sorted(bodies))

    def _group(self, names):
        joints = np.array([self.model.joint(n).id for n in names])
        return (
            self.model.jnt_qposadr[joints].copy(),
            self.model.jnt_dofadr[joints].copy(),
            np.array([self.model.actuator(n).id for n in names]),
        )


def configure_wrist_constraints(model):
    """Preserve Botyard angle bounds, with a numerical stop inside the boundary.

    Hardware source: references/hardware/boya_gs_s1.json. These constraint
    parameters are a simulation adaptation, not calibrated hardware stiffness.
    No integration state is clipped or rewritten by this function.
    """
    joints = np.array([model.joint(name).id for name in WRIST_JOINTS])
    expected = np.deg2rad([[-15.0, 15.0], [-15.0, 40.0]])
    if not np.all(model.jnt_limited[joints]) or not np.allclose(
        model.jnt_range[joints], expected, atol=1e-6
    ):
        raise ValueError("Boya wrist bounds differ from the audited gs_s1 hardware description")
    solref = [max(0.002, 2 * model.opt.timestep), 1.0]
    solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
    margin = float(np.deg2rad(2.0))
    model.jnt_solref[joints] = solref
    model.jnt_solimp[joints] = solimp
    model.jnt_margin[joints] = margin
    return {
        "version": 2,
        "joints": list(WRIST_JOINTS),
        "position_limits_rad": model.jnt_range[joints].tolist(),
        "solref": solref,
        "solimp": solimp,
        "margin_rad": margin,
        "violation_tolerance_rad": WRIST_LIMIT_TOLERANCE_RAD,
        "source": "references/hardware/boya_gs_s1.json",
        "provenance": "numerical stop adaptation; not measured hardware stiffness",
    }


def merge_hand_command(wrists, fingers):
    """One publisher owns the combined 18-position Boya command."""
    wrists, fingers = np.asarray(wrists), np.asarray(fingers)
    if wrists.shape != (2,) or fingers.shape != (16,):
        raise ValueError("Expected 2 wrist positions and 16 finger positions")
    out = np.concatenate((wrists, fingers))
    if not np.all(np.isfinite(out)):
        raise ValueError("Joint commands must be finite")
    return out


def mimic_constraint_mode(simulation):
    """Absent fields retain the original soft URDF coupling representation."""
    mode = simulation.get("mimic_constraint_mode", "urdf_soft_v1")
    if mode not in ("urdf_soft_v1", "rigid_ratio_v1"):
        raise ValueError("Unknown Boya mimic constraint mode")
    return mode


def configure_mimic_constraints(model, simulation):
    """Represent the audited 1:1 URDF ratios with bounded numerical compliance.

    This is a numerical rigid-ratio approximation, not calibrated tendon or
    gearbox stiffness. The existing 2 ms critically damped recovery, physical
    inertias, drives, limits and all four passive coordinates are retained.
    """
    mode = mimic_constraint_mode(simulation)
    if mode == "urdf_soft_v1":
        return None
    for child, parent in MIMIC_JOINTS:
        equality = model.equality(f"mimic_{child}")
        if (int(model.eq_type[equality.id]) != int(mujoco.mjtEq.mjEQ_JOINT)
                or int(equality.obj1id[0]) != model.joint(child).id
                or int(equality.obj2id[0]) != model.joint(parent).id
                or not np.array_equal(equality.data[:5], [0, 1, 0, 0, 0])):
            raise ValueError("Boya mimic differs from the audited 1:1 URDF relation")
        # MuJoCo clamps constraint impedance to [0.0001, 0.9999]. Constant
        # maximum impedance avoids the original load-dependent 0.95--0.995
        # compliance without changing the recovery time or clipping state.
        equality.solimp[:2] = 0.9999
    return {"mode": mode, "impedance": 0.9999,
            "damping": "joint",
            "interpretation": "numerical rigid URDF ratio; not hardware compliance"}


def integrator_mode(simulation):
    mode = simulation.get("integrator", "implicitfast")
    if mode not in ("implicitfast", "discrete"):
        raise ValueError("Unknown reconstructed task integrator")
    return mode


def configure_integrator(model, simulation):
    mode = integrator_mode(simulation)
    model.opt.integrator = (mujoco.mjtIntegrator.mjINT_DISCRETE if mode == "discrete"
                            else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    return mode
