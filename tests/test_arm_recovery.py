"""Contact target latching, safe retry ordering, task isolation and replay."""

import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.arm_recovery import (
    ALIGN,
    BLOCKED,
    CONTACT,
    MODE,
    REACH,
    RETREAT,
    STATE_NAMES,
    RecoverySettings,
    advance,
    initial_state,
)
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def test_contact_freezes_old_target_and_retreat_requires_separation_before_lateral_motion():
    position = np.array([[0.25, 0.15, 0.65]])
    offset = np.array([[0.13, 0.0, -0.07]])
    palm = position - offset
    state = initial_state(position, palm)
    settings = RecoverySettings()

    def update(at, obj, contact=0, lifting=False, valid=True):
        nonlocal state
        state["contact"][:] = contact
        state = advance(
            state,
            at,
            obj,
            np.zeros((1, 3)),
            offset,
            np.array([valid]),
            np.array([lifting]),
            0.084,
            settings,
        )
        return state

    # Free approach may track an external position change.
    update(palm, position + [0.0, 0.02, 0.0])
    expected = state["target"].copy()
    # A transient prior-substep contact is sufficient, even if it has ended now.
    update(palm, position + [0.0, 0.03, 0.0], contact=1)
    assert state["stage"][0] == CONTACT
    np.testing.assert_array_equal(state["target"], expected)
    update(palm, position + [0.0, 0.05, 0.0])
    np.testing.assert_array_equal(state["target"], expected)
    update(palm, position + [0.0, 0.10, 0.0])
    assert state["stage"][0] == RETREAT and not state["engage_allowed"][0]
    np.testing.assert_array_equal(state["target"][:, :2], palm[:, :2])
    vertical_goal = state["target"].copy()
    update(vertical_goal, position + [0.0, 0.20, 0.0], contact=1)
    assert state["stage"][0] == RETREAT  # Arrival alone cannot permit lateral motion.
    np.testing.assert_array_equal(state["target"], vertical_goal)
    update(vertical_goal, position + [0.0, 0.20, 0.0])
    assert state["stage"][0] == ALIGN
    assert state["target"][0, 2] >= vertical_goal[0, 2]
    above = state["target"].copy()
    for _ in range(3):
        update(above, position + [0.0, 0.20, 0.0])
    assert state["stage"][0] == REACH and state["retries"][0] == 1
    np.testing.assert_allclose(state["target"], position + [0.0, 0.20, 0.0] - offset)


def test_recovery_is_bounded_and_lifting_does_not_force_open_a_grasp():
    pos = np.array([[0.25, 0.15, 0.65]])
    palm, offset = pos + [0.0, 0.0, 0.15], np.array([[0.0, 0.0, -0.15]])
    state = initial_state(pos, palm)
    state["stage"][:] = CONTACT
    settings = RecoverySettings()
    state = advance(
        state,
        palm,
        pos + [0.10, 0.0, 0.15],
        np.zeros((1, 3)),
        offset,
        np.ones(1, bool),
        np.ones(1, bool),
        0.084,
        settings,
    )
    assert state["stage"][0] == CONTACT and state["engage_allowed"][0]
    state["retries"][:] = settings.maximum_retries
    state = advance(
        state,
        palm,
        pos + [0.10, 0.0, 0.0],
        np.zeros((1, 3)),
        offset,
        np.ones(1, bool),
        np.zeros(1, bool),
        0.084,
        settings,
    )
    assert state["stage"][0] == BLOCKED and not state["engage_allowed"][0]
    np.testing.assert_array_equal(state["target"], palm)
    state["stage"][:] = RETREAT
    state["elapsed"][:] = settings.retreat_timeout
    state["target"][:] = palm + [0.0, 0.0, 0.12]
    state = advance(
        state,
        palm,
        pos,
        np.zeros((1, 3)),
        offset,
        np.ones(1, bool),
        np.zeros(1, bool),
        0.084,
        settings,
    )
    assert state["stage"][0] == BLOCKED


def test_cpu_recovery_changes_only_arm_commands_and_does_not_reengage_during_retreat(
    object_bank, tmp_path
):
    config = copy.deepcopy(object_bank.config)
    config["task"]["arm_reach_mode"] = MODE
    env = PaperTaskEnv(ObjectBank(tmp_path, config), evaluation=True)
    before = {key: getattr(env.data, key).copy() for key in ("qpos", "qvel", "ctrl")}
    observation = env.observations()["student"].copy()
    env.recovery_state["contact"][:] = 1
    env.recovery_state["anchor"][0, 0] -= 0.10  # A prior displaced-contact event.
    env.refresh_reach_estimate()
    assert env.recovery_state["stage"][0] == RETREAT
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(env.data, key), value)
    np.testing.assert_array_equal(env.observations()["student"], observation)
    # Deliberately wide test-only distance gate: recovery must still keep the hand open.
    env.task["engage_distance"] = 10.0
    action = np.r_[env.index.finger_limits.mean(axis=1), 1.0]
    _, _, _, _, info = env.step(action)
    assert not info["engaged"] and info["phase"] == "reach"
    assert info["arm_recovery_stage"] == RETREAT
    assert np.all(env.data.qfrc_applied[env.index.object_dof : env.index.object_dof + 6] == 0)
    assert np.all(env.data.xfrc_applied == 0)


def test_checkpoint_rejects_different_recovery_settings_with_relaxed_assets(object_bank, tmp_path):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    config = copy.deepcopy(object_bank.config)
    config["task"]["arm_reach_mode"] = MODE
    env = CPUVectorTask(ObjectBank(tmp_path, config))
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "guarded.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["task"]["recovery_displacement"] = 0.08
    with pytest.raises(ValueError, match="arm reach estimate"):
        load_checkpoint(path, env, require_same_assets=False)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_warp_recovery_graph_replay_reset_isolation_and_numpy_parity(object_bank, tmp_path):
    import torch

    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.warp_task import WarpTask

    config = copy.deepcopy(object_bank.config)
    config["task"].update(
        arm_reach_mode=MODE, physics_dt=0.0005, policy_steps=168, palm_ik_reference="command_margin"
    )
    config["simulation"].update(
        integrator="discrete",
        mimic_constraint_mode="rigid_ratio_v1",
        normal_contact_profile="discrete_resolved_v1",
        mesh_polygon_normal_mode="newell_v1",
    )
    env = WarpTask(ObjectBank(tmp_path, config), worlds=2, evaluation=True)
    env.reset(randomize=False)
    env.recovery_contact[:] = 1
    env.recovery_anchor[:, 0] -= 0.10
    initial = {name: getattr(env, "recovery_" + name).cpu().numpy().copy() for name in STATE_NAMES}
    expected = advance(
        initial,
        env.site_position.cpu().numpy(),
        env.object_position.cpu().numpy(),
        env.qvel[:, env.index.object_dof : env.index.object_dof + 3].cpu().numpy(),
        env.reach_offset_world.cpu().numpy(),
        np.ones(2, bool),
        np.zeros(2, bool),
        env.policy_dt,
        env.recovery_settings,
    )
    env.refresh_reach_estimate()
    for name in STATE_NAMES:
        np.testing.assert_allclose(
            getattr(env, "recovery_" + name).cpu().numpy(), expected[name], atol=1e-7
        )
    assert bool((env.recovery_stage == RETREAT).all())
    saved = TaskSnapshot.capture(env)
    action = torch.zeros((2, 17), device=env.device)
    action[:, :16] = env.open_pose
    _, _, _, _, info = env.step(action)  # Actual CUDA capture and replay, not a mocked controller.
    assert not bool(info["engaged"].any())
    assert bool((info["wrist_limit_violation_rad"] == 0).all())
    target = env.recovery_target.clone()
    qpos = env.qpos.clone()
    saved.restore(env)
    env.step(action)
    torch.testing.assert_close(env.qpos, qpos, atol=3e-6, rtol=0)
    torch.testing.assert_close(env.recovery_target, target, atol=0, rtol=0)
    before = {name: getattr(env, "recovery_" + name)[0].clone() for name in STATE_NAMES}
    env.reset(torch.tensor([False, True], device=env.device), variant=1, randomize=False)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, "recovery_" + name)[0], value, atol=0, rtol=0)
    assert env.recovery_stage[1] == REACH and env.recovery_retries[1] == 0


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_warp_contact_accumulator_ignores_table_and_keeps_a_transient_touch():
    import warp as wp

    from boya_blind_grasp.episode_failure_device import hand_object_contacts

    # Worlds 0/1: object-table and hand-table. Only world 2 is hand-object.
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom name="table" type="plane" size="1 1 .1"/>
      <body name="hand"><geom type="sphere" size=".02"/></body>
      <body name="object"><geom type="sphere" size=".02"/></body>
    </worldbody></mujoco>""")
    device = "cuda:0"
    count = wp.array([3], dtype=int, device=device)
    world = wp.array([0, 1, 2], dtype=int, device=device)
    distances = wp.array([-0.001, -0.001, -0.001], dtype=float, device=device)
    geoms = wp.array([[0, 2], [0, 1], [1, 2]], dtype=wp.vec2i, device=device)
    bodies = wp.array(model.geom_bodyid, dtype=int, device=device)
    hand = wp.array([0, 1, 0], dtype=int, device=device)
    result = wp.zeros(3, dtype=int, device=device)
    args = [count, world, distances, geoms, bodies, hand, 2, result]
    wp.launch(hand_object_contacts, dim=3, inputs=args, device=device)
    np.testing.assert_array_equal(wp.to_torch(result).cpu().numpy(), [0, 0, 1])
    wp.to_torch(distances).fill_(0.01)  # Later separated contacts must not clear earlier contact.
    wp.launch(hand_object_contacts, dim=3, inputs=args, device=device)
    np.testing.assert_array_equal(wp.to_torch(result).cpu().numpy(), [0, 0, 1])
