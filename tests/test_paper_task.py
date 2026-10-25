"""Physical task invariants using a small, explicitly synthetic test object."""

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.control import Phase, velocity_reference_correction
from boya_blind_grasp.robot import RobotIndex, repository_root
from boya_blind_grasp.task import PaperTaskEnv


def test_object_bank_preserves_robot_mass_and_actuator_contract(object_bank):
    original = mujoco.MjModel.from_xml_path(str(repository_root() / "assets/scene.xml"))
    modified = object_bank.model
    for name in (original.body(i).name for i in range(1, original.nbody)):
        if name != "object":
            np.testing.assert_array_equal(original.body(name).mass, modified.body(name).mass)
            np.testing.assert_array_equal(original.body(name).inertia, modified.body(name).inertia)
    assert (modified.nq, modified.nv, modified.nu, modified.neq) == (35, 34, 24, 4)
    assert len(RobotIndex(modified).finger_qpos) == 16
    assert object_bank.metadata["original_paper_environment"] is False
    np.testing.assert_allclose(modified.body("object").ipos, 0, atol=1e-10)
    np.testing.assert_allclose(
        object_bank.variants[0].source_center, [0.13, 0.02, -0.04], atol=1e-7
    )
    np.testing.assert_allclose(object_bank.variants[0].vertices.mean(axis=0), 0, atol=1e-7)


def test_spawn_settles_and_fixed_home_lift_is_independent_of_spawn(object_bank):
    env = PaperTaskEnv(object_bank)
    env.config["randomization"]["gain_multiplier"] = [1, 1]
    env.reset(seed=1, variant=0)
    first_reach, first_lift, first_goal = (
        value.copy() for value in (env.reach_position, env.lift_position, env.goal)
    )
    assert env.elapsed == env.data.time == 0
    assert env.rest_height == pytest.approx(env.data.xpos[env.index.object_body, 2])
    env.reset(seed=2, variant=0)
    assert np.linalg.norm(first_reach - env.reach_position) > 0.001
    np.testing.assert_allclose(first_lift, env.lift_position, atol=2e-6)
    np.testing.assert_allclose(first_goal, env.goal, atol=2e-6)


def test_only_object_contacts_on_inner_cad_surfaces_count_as_coverage(object_bank):
    env = PaperTaskEnv(object_bank)
    surface = next(
        s for s in env.surfaces.surfaces.values() if env.model.body(s.body).name == "palm"
    )
    triangles = surface.vertices[surface.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:, None], 1e-15)
    face = int(np.argmax(normals @ surface.volar_axis))
    rotation = env.data.xmat[surface.body].reshape(3, 3)
    position = env.data.xpos[surface.body] + rotation @ triangles[face].mean(axis=0)
    normal = rotation @ normals[face]
    assert env.surfaces.contains(env.data, surface.geom, position, normal)
    assert not env.surfaces.contains(env.data, surface.geom, position, -normal)
    assert not env.surfaces.contains(env.data, surface.geom, position + normal * 0.02, normal)

    object_geom = env.bank.object_geoms[0]
    table_geom = env.model.geom("table").id
    other_hand_geom = next(s.geom for s in env.surfaces.surfaces.values() if s.body != surface.body)
    link = list(env.index.contact_bodies).index(surface.body)
    student = env.observations()["student"].copy()
    # Explicit contacts isolate coverage from the privileged teacher's wider
    # environment-contact signal, including MuJoCo's two geom orderings.
    cases = (
        (surface.geom, object_geom, position, normal, 0.0, 1, 1),
        (surface.geom, object_geom, position, -normal, 0.0, 1, 0),
        (surface.geom, object_geom, position + normal * 0.02, normal, 0.0, 1, 0),
        (surface.geom, table_geom, position, normal, 0.0, 1, 0),
        (surface.geom, other_hand_geom, position, normal, 0.0, 0, 0),
        (surface.geom, object_geom, position, normal, 0.001, 0, 0),
        (object_geom, surface.geom, position, -normal, 0.0, 1, 1),
    )
    for first, second, contact_position, contact_normal, distance, any_flag, inner_flag in cases:
        env.data.ncon = 0
        contact = mujoco.MjContact()
        contact.geom = [first, second]
        contact.geom1, contact.geom2 = first, second
        contact.pos = contact_position
        contact.frame[:3] = contact_normal
        contact.dist = distance
        assert mujoco.mj_addContact(env.model, env.data, contact) == 0
        any_contact, inner_contact = env.surfaces.contacts(env.model, env.data, env.index)
        assert any_contact[link] == any_flag
        assert inner_contact[link] == inner_flag
        assert int(inner_contact.sum()) == inner_flag
        observation = env.observations()
        assert observation["teacher"][link] == any_flag
        np.testing.assert_array_equal(observation["student"], student)


def test_open_hand_lift_and_high_score_do_not_reward_or_succeed_without_object(object_bank):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(randomize=False, variant=0)
    initial_height = env.data.site_xpos[env.index.palm_site, 2]
    env.engaged = True
    action = np.r_[env.open_pose, 1.0]
    for _ in range(24):
        _, _, _, _, info = env.step(action)
    assert env.fsm.phase == Phase.LIFT
    assert env.data.site_xpos[env.index.palm_site, 2] > initial_height + 0.1
    assert info["reward_terms"]["coverage"] == 0
    assert info["reward_terms"]["height"] < 0.001
    assert info["reward_terms"]["hold"] == 0
    assert not info["success"]


def test_student_observation_has_no_object_or_arm_state_path(object_bank):
    env = PaperTaskEnv(object_bank)
    before = env.observations()
    env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3] += [0.05, 0.04, 0.03]
    env.data.qvel[env.index.object_dof : env.index.object_dof + 3] = 0.3
    env.data.qpos[env.index.palm_qpos] += 0.01
    mujoco.mj_forward(env.model, env.data)
    after = env.observations()
    np.testing.assert_array_equal(before["student"], after["student"])
    assert not np.array_equal(before["teacher"], after["teacher"])
    assert not np.array_equal(before["critic"], after["critic"])
    assert after["student"].shape == (160,)


def test_object_change_updates_inertia_and_keeps_free_joint(object_bank):
    env = PaperTaskEnv(object_bank)
    env.reset(variant=0, randomize=False)
    first_mass = env.model.body_mass[env.index.object_body]
    first_inertia = env.model.body_inertia[env.index.object_body].copy()
    env.reset(variant=1, randomize=False)
    assert env.model.body_mass[env.index.object_body] == pytest.approx(first_mass * 0.8**3)
    np.testing.assert_allclose(
        env.model.body_inertia[env.index.object_body], first_inertia * 0.8**5
    )
    joint = env.model.joint("object_free")
    assert joint.type[0] == mujoco.mjtJoint.mjJNT_FREE


def test_hold_completed_after_nominal_deadline_is_not_success(object_bank):
    object_bank.config["task"].update(episode_seconds=0.1, hold_seconds=0.101)
    env = PaperTaskEnv(object_bank)
    env.goal = env.data.xpos[env.index.object_body].copy()
    action = np.r_[env.open_pose, 0.0]
    env.step(action)
    _, _, _, truncated, info = env.step(action)
    assert truncated and not info["success"]
    assert env.hold_steps == 100


def test_full_pd_velocity_reference_respects_original_actuator_saturation(object_bank):
    env = PaperTaskEnv(object_bank)
    saved_command = env.data.ctrl.copy()
    actuators, dofs, qpos = env.robot_act, env.robot_dofs, env.robot_qpos
    for speed in (-10.0, 10.0):
        velocity = np.full(24, speed)
        velocity_reference_correction(env.model, env.data, actuators, qpos, dofs, velocity)
        mujoco.mj_fwdActuation(env.model, env.data)
        gain, bias = env.model.actuator_gainprm[actuators], env.model.actuator_biasprm[actuators]
        full_pd = (
            gain[:, 0] * env.data.ctrl[actuators]
            + bias[:, 0]
            + bias[:, 1] * env.data.qpos[qpos]
            + bias[:, 2] * (env.data.qvel[dofs] - velocity)
        )
        expected = np.clip(
            full_pd,
            env.model.actuator_forcerange[actuators, 0],
            env.model.actuator_forcerange[actuators, 1],
        )
        actual = env.data.actuator_force[actuators] + env.data.qfrc_applied[dofs]
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_array_equal(env.data.ctrl, saved_command)


@pytest.mark.parametrize("name", ["FAJ3", "FAJ1"])
@pytest.mark.parametrize("side", [0, 1])
def test_loaded_wrist_stop_respects_hardware_angle_bounds(object_bank, name, side):
    env = PaperTaskEnv(object_bank)
    joint = env.model.joint(name)
    qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    bound = env.model.jnt_range[joint.id, side]
    direction = -1.0 if side == 0 else 1.0
    env.data.qpos[qpos] = bound - direction * np.deg2rad(2)
    env.data.ctrl[env.model.actuator(name).id] = bound
    mujoco.mj_forward(env.model, env.data)
    # An external load must be stopped by dynamics, without qpos clipping.
    env.data.qfrc_applied[dof] = direction * 2.0
    maximum_overrun = 0.0
    for _ in range(500):
        mujoco.mj_step(env.model, env.data)
        maximum_overrun = max(maximum_overrun, direction * (env.data.qpos[qpos] - bound))
    assert maximum_overrun < np.deg2rad(0.1)
    assert env.model.jnt_range[joint.id, side] == bound
    assert sum(int(w.number) for w in env.data.warning) == 0


def test_cpu_transient_wrist_overrun_is_rejected_even_when_final_angle_recovers(object_bank):
    env = PaperTaskEnv(object_bank)
    joint = env.model.joint("FAJ1")
    env.data.qpos[int(joint.qposadr[0])] = env.model.jnt_range[joint.id, 0] - np.deg2rad(5)
    mujoco.mj_forward(env.model, env.data)
    action = np.r_[env.open_pose, 0.0]
    with pytest.raises(FloatingPointError, match="wrist angle"):
        env.step(action)
    # The final state alone would have missed this brief excursion.
    assert env.data.qpos[int(joint.qposadr[0])] >= env.model.jnt_range[joint.id, 0]


@pytest.mark.parametrize("invalid", ["missing", "wrist", "nan", "outside"])
def test_fixed_pregrasp_rejects_incomplete_or_unsafe_configuration(object_bank, invalid):
    pose = object_bank.config["pregrasp"]
    if invalid == "missing":
        del pose["THJ4"]
    elif invalid == "wrist":
        pose["FAJ3"] = 0.0
    elif invalid == "nan":
        pose["THJ4"] = float("nan")
    else:
        pose["THJ4"] = 2.0
    with pytest.raises(ValueError, match="Pregrasp"):
        PaperTaskEnv(object_bank)


def test_fixed_pregrasp_overrides_finger_action_before_engage(object_bank):
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(randomize=False, variant=0)
    env.step(np.r_[env.index.finger_limits[:, 1], 1.0])
    assert not env.engaged
    assert env.fsm.phase == Phase.REACH
    np.testing.assert_array_equal(env.finger_target.q, env.open_pose)


@pytest.mark.parametrize("ik_reference", ["measured", "bounded", "command_margin"])
def test_open_pregrasp_reaches_position_and_orientation_without_pushing_object(
    object_bank, ik_reference
):
    object_bank.config["task"]["palm_ik_reference"] = ik_reference
    env = PaperTaskEnv(object_bank, evaluation=True)
    env.reset(randomize=False, variant=0)
    initial_object = env.data.xpos[env.index.object_body].copy()
    penetration = 0.0

    def check_contacts(current):
        nonlocal penetration
        for contact in current.data.contact:
            bodies = current.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if current.index.object_body not in bodies:
                penetration = max(penetration, -float(contact.dist))

    for _ in range(72):
        env.step(np.r_[env.open_pose, 0.0], observer=check_contacts)
    rotation = env.data.site_xmat[env.index.palm_site].reshape(3, 3)
    angle = np.arccos(np.clip((np.trace(env.reach_rotation @ rotation.T) - 1) / 2, -1, 1))
    assert np.linalg.norm(env.data.site_xpos[env.index.palm_site] - env.reach_position) < 0.003
    assert angle < np.deg2rad(0.5)
    assert penetration == 0
    assert np.linalg.norm(env.data.xpos[env.index.object_body] - initial_object) < 0.001
