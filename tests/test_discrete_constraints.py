import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.robot import MIMIC_JOINTS, configure_integrator, configure_mimic_constraints
from boya_blind_grasp.task import ObjectBank


def loaded_model(bank, integrator):
    model = copy.copy(bank.model)
    configure_integrator(model, {"integrator": integrator})
    configure_mimic_constraints(model, {"mimic_constraint_mode": "rigid_ratio_v1"})
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    model.opt.tolerance = 1e-12
    data = mujoco.MjData(model)
    for child, parent in MIMIC_JOINTS:
        c, p = model.joint(child), model.joint(parent)
        data.qpos[c.qposadr], data.qpos[p.qposadr] = 0.6, 0.5
        data.ctrl[model.actuator(parent).id] = 0.8
        data.qfrc_applied[c.dofadr] = 0.1
        data.qfrc_applied[p.dofadr] = -0.1
    return model, data


def test_discrete_uses_same_effective_metric_for_constraint_and_step(object_bank):
    errors = {}
    for integrator in ("implicitfast", "discrete"):
        model, data = loaded_model(object_bank, integrator)
        mujoco.mj_forward(model, data)
        predicted, velocity = data.qacc.copy(), data.qvel.copy()
        mujoco.mj_step(model, data)
        actual = (data.qvel - velocity) / model.opt.timestep
        relative = []
        for child, parent in MIMIC_JOINTS:
            c, p = model.joint(child).dofadr[0], model.joint(parent).dofadr[0]
            relative.append(abs((actual[c] - actual[p]) - (predicted[c] - predicted[p])))
        errors[integrator] = max(relative)
    assert errors["implicitfast"] > 1000
    assert errors["discrete"] < 1e-5


def test_integrator_is_versioned_without_changing_physical_parameters(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["simulation"]["integrator"] = "implicitfast"
    legacy = ObjectBank(tmp_path, config)
    assert legacy.metadata == object_bank.metadata
    config["simulation"]["integrator"] = "discrete"
    current = ObjectBank(tmp_path, config)
    assert current.fingerprint != legacy.fingerprint
    assert current.metadata["integrator"] == "discrete"
    for field in (
        "body_mass",
        "body_inertia",
        "dof_armature",
        "dof_damping",
        "jnt_range",
        "jnt_solref",
        "jnt_solimp",
        "eq_data",
        "eq_solref",
        "eq_solimp",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "geom_solref",
        "geom_solimp",
    ):
        np.testing.assert_array_equal(getattr(current.model, field), getattr(legacy.model, field))


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_discrete_cpu_warp_agree_under_opposing_coupling_load(object_bank):
    from boya_blind_grasp.warp_backend import WarpPhysics

    model, data = loaded_model(object_bank, "discrete")
    physics = WarpPhysics(
        model,
        data,
        worlds=2,
        collision_kernel=object_bank.config["simulation"].get("warp_collision_kernel", "legacy"),
    )
    for _ in range(50):
        mujoco.mj_step(model, data)
        physics.step()
    for world in range(2):
        gpu = physics.copy_world(world)
        np.testing.assert_allclose(gpu.qpos, data.qpos, atol=5e-6, rtol=1e-5)
        np.testing.assert_allclose(gpu.qvel, data.qvel, atol=5e-4, rtol=1e-4)
