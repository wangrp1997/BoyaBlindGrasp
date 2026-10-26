"""Behavioral regression for MuJoCo #3691's nearly-collinear polygon."""

import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.mesh_normals import configure_polygon_normals, polygon_normal_mode
from boya_blind_grasp.task import ObjectBank


def plate_model():
    # Upstream #3691's nine-vertex plate. Its roof is ~0.76 mm above the box bottom.
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <asset><mesh name="plate" vertex="
      -0.4 -0.4 0.01  0.4 -0.4 0.01  0.4 0.4 0.01  -0.4 0.4 0.01
      0 0.4 0.0101  -0.4 -0.4 -0.01  0.4 -0.4 -0.01
      0.4 0.4 -0.01  -0.4 0.4 -0.01"/></asset>
      <worldbody>
        <geom type="mesh" mesh="plate"/>
        <body pos="0 0 0.1093"><freejoint/>
          <geom type="box" size="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>""")


def assert_plate_contacts(contacts):
    assert len(contacts) >= 2
    for contact in contacts:
        assert -0.001 < contact.dist < 0
        assert abs(contact.frame[2]) > 0.999


def test_whole_outline_repairs_depth_and_normal_with_multiccd_enabled():
    model = plate_model()
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    assert min(c.dist for c in data.contact) < -0.1  # Observed compiler defect.
    unchanged = {
        key: getattr(model, key).copy()
        for key in ("mesh_vert", "mesh_face", "mesh_polyvert", "mesh_pos", "mesh_quat",
                    "body_mass", "body_inertia", "geom_friction", "geom_solref", "geom_solimp")
    }
    flags = model.opt.disableflags
    report = configure_polygon_normals(model, {"mesh_polygon_normal_mode": "newell_v1"})
    assert report["changed_over_1_deg"] >= 1
    assert report["degenerate"] == 0
    assert model.opt.disableflags == flags
    assert not flags & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    for key, value in unchanged.items():
        np.testing.assert_array_equal(getattr(model, key), value)
    mujoco.mj_fwdPosition(model, data)
    assert_plate_contacts(data.contact)
    query = mujoco.mj_geomDistance(model, data, 0, 1, 1, None)
    assert max(abs(c.dist - query) for c in data.contact) < 0.0001
    start = data.qpos.copy()
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.qpos[:3] - start[:3]) < 0.002
    assert np.linalg.norm(data.qvel) < 0.002


def test_polygon_normal_mode_preserves_legacy_identity(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["simulation"]["mesh_polygon_normal_mode"] = "compiled"
    legacy = ObjectBank(tmp_path, config)
    assert legacy.metadata == object_bank.metadata
    np.testing.assert_array_equal(legacy.model.mesh_polynormal, object_bank.model.mesh_polynormal)
    config["simulation"]["mesh_polygon_normal_mode"] = "newell_v1"
    fixed = ObjectBank(tmp_path, config)
    assert fixed.fingerprint != legacy.fingerprint
    assert fixed.metadata["mesh_polygon_normal_mode"] == "newell_v1"
    with pytest.raises(ValueError, match="polygon normal mode"):
        polygon_normal_mode({"mesh_polygon_normal_mode": "unknown"})


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_cpu_warp_both_use_repaired_multicontact_normals():
    from boya_blind_grasp.warp_backend import WarpPhysics

    model = plate_model()
    configure_polygon_normals(model, {"mesh_polygon_normal_mode": "newell_v1"})
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert_plate_contacts(data.contact)
    physics = WarpPhysics(model, data, worlds=2,
                          collision_kernel=os.environ.get("BOYA_TEST_COLLISION_KERNEL", "legacy"))
    physics.mw.forward(physics.model, physics.data)
    physics.wp.synchronize()
    n = int(physics.data.nacon.numpy()[0])
    depths = physics.data.contact.dist.numpy()[:n]
    normals = physics.data.contact.frame.numpy()[:n, 0, 2]
    assert n >= 4
    assert np.all((-0.001 < depths) & (depths < 0))
    assert np.all(abs(normals) > 0.999)
