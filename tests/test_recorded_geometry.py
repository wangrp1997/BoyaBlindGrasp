"""Saved-pose visualization must compose the selected mesh's actual transform."""

import copy
from dataclasses import replace

import mujoco
import numpy as np

from boya_blind_grasp.visualization import set_recorded_object_geometry


def test_swapped_recorded_mesh_uses_geom_frame_instead_of_stale_inertial_shortcut(object_bank):
    model = copy.copy(object_bank.model)
    data = mujoco.MjData(model)
    source = object_bank.variants[0]
    local_quat, body_quat = np.empty(4), np.empty(4)
    mujoco.mju_euler2Quat(local_quat, np.array([.7, -.4, .1]), "xyz")
    mujoco.mju_euler2Quat(body_quat, np.array([-.3, .2, 1.0]), "xyz")
    variant = replace(source, geom={**source.geom,
                                   "geom_quat": local_quat,
                                   "geom_pos": np.array([.03, -.02, .01])})
    address = object_bank.index.object_qpos
    data.qpos[address:address + 7] = [.2, .1, .65, *body_quat]
    for geom in object_bank.object_geoms:
        model.geom_sameframe[geom] = 2
        model.geom_pos[geom] = variant.geom["geom_pos"]
        model.geom_quat[geom] = variant.geom["geom_quat"]
    mujoco.mj_kinematics(model, data)
    geom = object_bank.object_geoms[0]
    wrong_position = data.geom_xpos[geom].copy()
    rotation, local_rotation = np.empty(9), np.empty(9)
    mujoco.mju_quat2Mat(rotation, body_quat)
    mujoco.mju_quat2Mat(local_rotation, local_quat)
    expected_position = data.qpos[address:address + 3] + (
        rotation.reshape(3, 3) @ variant.geom["geom_pos"])
    expected_rotation = rotation.reshape(3, 3) @ local_rotation.reshape(3, 3)
    assert np.linalg.norm(wrong_position - expected_position) > .001
    state = data.qpos.copy()
    set_recorded_object_geometry(model, object_bank.object_geoms, variant)
    mujoco.mj_kinematics(model, data)
    np.testing.assert_array_equal(data.qpos, state)
    for geom in object_bank.object_geoms:
        np.testing.assert_allclose(data.geom_xpos[geom], expected_position, atol=1e-12)
        np.testing.assert_allclose(
            data.geom_xmat[geom].reshape(3, 3), expected_rotation, atol=1e-12)
