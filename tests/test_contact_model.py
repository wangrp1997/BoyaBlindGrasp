import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.contact_model import configure_normal_contacts, normal_contact_profile
from boya_blind_grasp.task import ObjectBank


def loaded_block():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.001" integrator="discrete"/>
      <default><geom solref="0.008 1"/></default>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <body pos="0 0 0.025"><freejoint/>
          <geom type="box" size="0.025 0.025 0.025" mass="0.08"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    data.qfrc_applied[2] = -20.0
    return model, data


def test_reference_normal_contact_reduces_deformation_under_the_same_load():
    depths = {}
    for mode in ("geom_defaults", "reference_rigid_v1"):
        model, data = loaded_block()
        configure_normal_contacts(model, {"normal_contact_profile": mode})
        for _ in range(1000):
            mujoco.mj_step(model, data)
        depths[mode] = 0.025 - float(data.qpos[2])
        assert np.linalg.norm(data.qvel) < 1e-4
    assert 0 < depths["reference_rigid_v1"] < 0.0005
    assert depths["reference_rigid_v1"] < depths["geom_defaults"] / 4


def test_normal_profile_is_versioned_and_preserves_other_physical_parameters(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["simulation"]["normal_contact_profile"] = "geom_defaults"
    legacy = ObjectBank(tmp_path, config)
    assert legacy.metadata == object_bank.metadata
    config["simulation"]["normal_contact_profile"] = "reference_rigid_v1"
    fixed = ObjectBank(tmp_path, config)
    assert fixed.fingerprint != legacy.fingerprint
    for key in ("body_mass", "body_inertia", "dof_armature", "dof_damping", "jnt_range",
                "eq_solref", "eq_solimp", "actuator_gainprm", "actuator_biasprm",
                "actuator_forcerange", "geom_friction", "geom_condim"):
        np.testing.assert_array_equal(getattr(fixed.model, key), getattr(legacy.model, key))
    assert fixed.metadata["normal_contact_profile"] == "reference_rigid_v1"
    with pytest.raises(ValueError, match="normal contact profile"):
        normal_contact_profile({"normal_contact_profile": "unknown"})


def test_resolved_contact_requires_discrete_and_uses_the_actual_timestep(object_bank, tmp_path):
    model, _ = loaded_block()
    simulation = {"normal_contact_profile": "discrete_resolved_v1"}
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    with pytest.raises(ValueError, match="requires the discrete"):
        configure_normal_contacts(model, simulation)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    model.opt.timestep = 0.0005
    report = configure_normal_contacts(model, simulation)
    np.testing.assert_array_equal(model.geom_solref[:, 0], 0.0005)
    assert report["normal_solref"] == [0.0005, 1.0]
    config = copy.deepcopy(object_bank.config)
    config["simulation"].update(simulation, integrator="discrete")
    resolved = ObjectBank(tmp_path, config)
    config["simulation"]["normal_contact_profile"] = "reference_rigid_v1"
    reference = ObjectBank(tmp_path, config)
    assert resolved.fingerprint != reference.fingerprint
    assert resolved.metadata["normal_contact_profile"] == "discrete_resolved_v1"
    for key in ("body_mass", "body_inertia", "dof_armature", "dof_damping", "jnt_range",
                "eq_solref", "eq_solimp", "actuator_gainprm", "actuator_biasprm",
                "actuator_forcerange", "geom_friction", "geom_condim", "geom_solimp"):
        np.testing.assert_array_equal(getattr(resolved.model, key), getattr(reference.model, key))


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
@pytest.mark.parametrize("mode", ["reference_rigid_v1", "discrete_resolved_v1"])
@pytest.mark.parametrize("dt", [0.001, 0.0005])
def test_reference_profile_cpu_warp_carry_the_same_constant_load(mode, dt):
    from boya_blind_grasp.warp_backend import WarpPhysics

    model, data = loaded_block()
    model.opt.timestep = dt
    configure_normal_contacts(model, {"normal_contact_profile": mode})
    mujoco.mj_forward(model, data)
    physics = WarpPhysics(model, data, worlds=2,
                          collision_kernel=os.environ.get("BOYA_TEST_COLLISION_KERNEL", "legacy"))
    for _ in range(200):
        mujoco.mj_step(model, data)
        physics.step()
    for world in range(2):
        gpu = physics.copy_world(world)
        np.testing.assert_allclose(gpu.qpos, data.qpos, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(gpu.qvel, data.qvel, atol=1e-4, rtol=1e-4)
