import mujoco
import numpy as np
import pytest

from boya_blind_grasp.grasp_recovery import RetreatReacquire
from boya_blind_grasp.task import PaperTaskEnv


def test_planning_checks_every_active_piece_and_leaves_real_state_unchanged(object_bank):
    pytest.importorskip("scipy")
    from boya_blind_grasp.grasp_planning import GraspGeometry

    env = PaperTaskEnv(object_bank, evaluation=True)
    state = {k: getattr(env.data, k).copy() for k in ("qpos", "qvel", "ctrl")}
    geometry = GraspGeometry(env)
    expected = {g for g in range(env.model.ngeom)
                if env.model.geom_bodyid[g] == env.index.object_body
                and env.model.geom_contype[g]}
    assert set(geometry.objects) == expected
    geometry.apply(np.array([0., .065, .13]), env.reach_rotation, env.open_pose)
    for key, value in state.items():
        np.testing.assert_array_equal(getattr(env.data, key), value)
    # A target already at the current pose is reachable, including near-zero joints.
    result = geometry.solve_ik(geometry.origin, geometry.rotation, env.open_pose)
    assert result["position_error_mm"] < .01
    assert result["rotation_error_deg"] < .01
    probe = mujoco.MjData(env.model)
    probe.qpos[:] = env.data.qpos
    probe.qpos[env.index.palm_qpos[0]] += .025
    mujoco.mj_kinematics(env.model, probe)
    result = geometry.solve_ik(probe.site_xpos[env.index.palm_site].copy(),
                               probe.site_xmat[env.index.palm_site].reshape(3, 3).copy(),
                               env.open_pose)
    assert result["position_error_mm"] < .01
    assert result["rotation_error_deg"] < .01


def test_all_object_collision_geoms_are_queried_including_a_later_piece(object_bank):
    pytest.importorskip("scipy")
    from boya_blind_grasp.grasp_planning import GraspGeometry

    # Build an explicit second collision geom on the same object body. The
    # nearest piece is deliberately not the geom named object_geom.
    env = PaperTaskEnv(object_bank, evaluation=True)
    geometry = GraspGeometry(env)
    # Test the union query independently with an actual two-piece model.
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="object"><geom name="far" type="sphere" size=".02" pos=".5 0 0"/>
      <geom name="near" type="sphere" size=".02" pos=".08 0 0"/></body>
      <geom name="hand" type="sphere" size=".02"/>
    </worldbody></mujoco>''')
    geometry.model, geometry.data = model, mujoco.MjData(model)
    geometry.objects = (model.geom("far").id, model.geom("near").id)
    mujoco.mj_forward(model, geometry.data)
    assert abs(geometry.distance(model.geom("hand").id) - .04) < 1e-12


def test_retreat_freezes_lateral_target_then_aligns_before_reapproach():
    anchor = np.array([.25, .15, .65])
    offset = np.array([.13, 0., -.07])
    palm = anchor - offset
    controller = RetreatReacquire(anchor, offset)
    obj = anchor + [0., .10, 0.]
    target, engage = controller.update(palm, obj, np.zeros(3), .084)
    assert controller.stage == "retreat" and not engage
    np.testing.assert_array_equal(target[:2], palm[:2])
    # Moving object must not pull the arm sideways during retreat.
    target2, _ = controller.update(palm, obj + [0., .1, 0.], np.zeros(3), .084)
    np.testing.assert_array_equal(target2, target)
    above, engage = controller.update(target, obj, np.zeros(3), .084)
    assert controller.stage == "align" and not engage
    np.testing.assert_allclose(above, obj - offset + [0., 0., .12])
    for _ in range(3):
        goal, engage = controller.update(above, obj, np.zeros(3), .084)
    assert controller.stage == "reach" and engage
    np.testing.assert_allclose(goal, obj - offset)
    assert controller.retries == 1


def test_recovery_does_not_release_secured_grasp_and_blocks_invalid_targets():
    anchor, offset = np.array([.25, .15, .65]), np.array([.13, 0., -.07])
    controller = RetreatReacquire(anchor, offset)
    palm = anchor - offset
    _, engage = controller.update(palm, anchor + [0., .1, .15], np.zeros(3),
                                  .084, grasp_secured=True)
    assert engage and controller.retries == 0
    goal, engage = controller.update(palm, anchor, np.zeros(3), .084, valid=False)
    assert not engage and controller.stage == "blocked"
    np.testing.assert_array_equal(goal, palm)


def test_retreat_timeout_stops_instead_of_descending_from_unreached_clearance():
    anchor, offset = np.array([.25, .15, .65]), np.array([.13, 0., -.07])
    controller = RetreatReacquire(anchor, offset)
    palm = anchor - offset
    for _ in range(51):
        target, engage = controller.update(palm, anchor + [0., .1, 0.], np.zeros(3), .084)
    assert controller.stage == "blocked" and not engage
    np.testing.assert_array_equal(target, palm)
