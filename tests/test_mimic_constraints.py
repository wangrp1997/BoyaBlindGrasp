import copy

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.robot import MIMIC_JOINTS, configure_mimic_constraints
from boya_blind_grasp.task import ObjectBank


def test_rigid_ratio_preserves_legacy_and_all_other_physics(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["simulation"]["mimic_constraint_mode"] = "urdf_soft_v1"
    old = ObjectBank(tmp_path, config)
    assert old.metadata == object_bank.metadata
    config["simulation"]["mimic_constraint_mode"] = "rigid_ratio_v1"
    new = ObjectBank(tmp_path, config)
    assert new.fingerprint != old.fingerprint
    for name in (
        "body_mass",
        "body_inertia",
        "dof_damping",
        "dof_armature",
        "jnt_range",
        "jnt_solref",
        "jnt_solimp",
        "eq_data",
        "eq_solref",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "geom_solref",
        "geom_solimp",
    ):
        np.testing.assert_array_equal(getattr(new.model, name), getattr(old.model, name))
    with pytest.raises(ValueError, match="mimic constraint mode"):
        configure_mimic_constraints(new.model, {"mimic_constraint_mode": "guess"})


def test_opposing_load_response_with_no_state_projection(object_bank):
    errors = []
    for mode in ("urdf_soft_v1", "rigid_ratio_v1"):
        model = copy.copy(object_bank.model)
        configure_mimic_constraints(model, {"mimic_constraint_mode": mode})
        model.geom_contype[:] = 0
        model.geom_conaffinity[:] = 0
        data = mujoco.MjData(model)
        pairs = []
        for child, parent in MIMIC_JOINTS:
            c, p = model.joint(child), model.joint(parent)
            pairs.append((int(c.qposadr[0]), int(p.qposadr[0])))
            data.qpos[c.qposadr] = data.qpos[p.qposadr] = 0.5
            data.ctrl[model.actuator(parent).id] = 0.5
            data.qfrc_applied[c.dofadr] = 0.1
            data.qfrc_applied[p.dofadr] = -0.1
        for _ in range(500):
            mujoco.mj_step(model, data)
        errors.append(max(abs(float(data.qpos[c] - data.qpos[p])) for c, p in pairs))
    assert errors[0] > 0.005
    assert errors[1] < 0.0005
    assert errors[1] < errors[0] / 20
