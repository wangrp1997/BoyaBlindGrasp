import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from boya_blind_grasp.learning import (  # noqa: E402
    CPUVectorTask,
    OnlineDAgger,
    TeacherPPO,
    generalized_advantage,
)
from boya_blind_grasp.networks import Teacher, decode_action  # noqa: E402
from boya_blind_grasp.tensor_math import euler_xyz_quat, quat_to_matrix, rotation_log  # noqa: E402


def test_time_limit_bootstrap_does_not_cross_episode_boundary():
    reward = torch.tensor([[2.0], [4.0]])
    value, following = torch.tensor([[1.0], [3.0]]), torch.tensor([[5.0], [7.0]])
    terminated, done = torch.tensor([[False], [False]]), torch.tensor([[True], [False]])
    advantage, returns = generalized_advantage(
        reward, value, following, terminated, done, 0.9, 0.95
    )
    torch.testing.assert_close(advantage, torch.tensor([[5.5], [7.3]]))
    torch.testing.assert_close(returns, torch.tensor([[6.5], [10.3]]))
    terminated[0] = True
    advantage, _ = generalized_advantage(reward, value, following, terminated, done, 0.9, 0.95)
    assert advantage[0].item() == pytest.approx(1)


def test_recurrent_actor_and_critic_reset_inside_minibatch_sequence():
    torch.manual_seed(11)
    model = Teacher(21)
    actor, critic = torch.randn(2, 3, 40), torch.randn(2, 3, 46)
    starts = torch.tensor([[False, True, False], [False, True, False]])
    hidden = torch.randn(1, 2, 256)
    action, value, _, _ = model.masked_sequence(actor, critic, starts, hidden, hidden * 2)
    expected_action, expected_value, _, _ = model(actor[:, 1:], critic[:, 1:])
    torch.testing.assert_close(action[:, 1:], expected_action)
    torch.testing.assert_close(value[:, 1:], expected_value)


def test_rotation_math_matches_mujoco_at_pi_and_nontrivial_euler():
    import mujoco

    euler = np.array([0.2, -0.4, 1.1])
    quat, matrix = np.zeros(4), np.zeros(9)
    mujoco.mju_euler2Quat(quat, euler, "xyz")
    q = euler_xyz_quat(torch.tensor(euler))
    np.testing.assert_allclose(q.numpy(), quat, atol=1e-12)
    mujoco.mju_quat2Mat(matrix, quat)
    np.testing.assert_allclose(quat_to_matrix(q).numpy(), matrix.reshape(3, 3), atol=1e-12)
    for axis in np.eye(3):
        pi_quat = torch.tensor([0, *axis], dtype=torch.float64)
        result = rotation_log(quat_to_matrix(pi_quat))
        np.testing.assert_allclose(result.numpy(), axis * np.pi, atol=1e-12)


@pytest.mark.parametrize("gesture_initialization", [False, True])
def test_ppo_updates_and_online_dagger_executes_student_and_resets_teacher(
    object_bank, tmp_path, gesture_initialization
):
    torch.set_num_threads(2)
    config = object_bank.config
    if gesture_initialization:
        config["teacher_initialization"] = {
            "mode": "canondex_wrap_v1",
            "template": "configs/gestures/canondex_five_finger_wrap_v1.json",
            "closure_fraction": 0.85,
            "joint_margin_rad": np.deg2rad(0.5),
        }
    config["task"]["episode_seconds"] = 0.168  # Only a unit-test horizon.
    config["ppo"].update(rollout_steps=4, sequence_length=2, epochs=1, minibatch_worlds=1)
    config["dagger"].update(
        rollout_steps=4, updates_per_rollout=2, batch_size=4, buffer_capacity=16
    )
    env = CPUVectorTask(object_bank, worlds=1, seed=4)
    with pytest.raises(ValueError, match="PCA"):
        TeacherPPO(env)
    trainer = TeacherPPO(env, allow_no_prior=True, seed=4)
    before = {key: value.clone() for key, value in trainer.teacher.state_dict().items()}
    rollout = trainer.collect()
    statistics = trainer.update(rollout)
    assert trainer.progress.episodes == 2
    assert statistics["gradient_norm"] > 0
    assert all(np.isfinite(value) for value in statistics.values())
    assert any(
        not torch.equal(before[key], value) for key, value in trainer.teacher.state_dict().items()
    )
    checkpoint = tmp_path / "teacher.pt"
    trainer.save(checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    assert saved["teacher_initialization"]["mode"] == (
        "canondex_wrap_v1" if gesture_initialization else "random_v1"
    )
    student = OnlineDAgger(env, checkpoint, seed=9)
    teacher_before = {key: value.clone() for key, value in student.teacher.state_dict().items()}
    original_step = env.step
    observed_actions = []

    def observe_step(action):
        expected = decode_action(student.student(student.observation["student"]), env.finger_limits)
        torch.testing.assert_close(action, expected)
        observed_actions.append(action.clone())
        return original_step(action)

    env.step = observe_step
    student.collect()
    assert len(observed_actions) == 4
    assert student.progress.episodes == 2
    assert student.replay.size == 4
    assert not torch.allclose(torch.cat(observed_actions), student.replay.action[:4])
    assert torch.count_nonzero(student.actor_hidden) == 0
    assert torch.count_nonzero(student.critic_hidden) == 0
    statistics = student.update()
    assert np.isfinite(statistics["full_action_mse"])
    for key, value in student.teacher.state_dict().items():
        torch.testing.assert_close(value, teacher_before[key])


@pytest.mark.parametrize("reference", [None, "command", "command_margin"])
def test_checkpoint_rejects_a_different_palm_control_reference(object_bank, tmp_path, reference):
    from boya_blind_grasp.learning import load_checkpoint

    if reference is None:
        object_bank.config["task"].pop("palm_ik_reference", None)  # Legacy measured configuration.
    else:
        object_bank.config["task"]["palm_ik_reference"] = reference
    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    checkpoint = tmp_path / "teacher.pt"
    trainer.save(checkpoint)
    load_checkpoint(checkpoint, env)
    env.config["task"]["palm_ik_reference"] = "command" if reference is None else "measured"
    with pytest.raises(ValueError, match="palm IK reference"):
        load_checkpoint(checkpoint, env)


def test_checkpoint_rejects_missing_collision_hull_compilation_mode(object_bank, tmp_path):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["assets"].pop("collision_mesh_compilation")
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="object collision compilation"):
        load_checkpoint(path, env)


@pytest.mark.parametrize("mode", ["hand_midpoint_v1", "dual_surface_witness_v1"])
def test_checkpoint_rejects_a_different_coverage_rule(object_bank, tmp_path, mode):
    from boya_blind_grasp.learning import load_checkpoint
    from boya_blind_grasp.task import ObjectBank

    object_bank.config["task"]["coverage_contact_mode"] = mode
    bank = ObjectBank(tmp_path, object_bank.config)
    env = CPUVectorTask(bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    checkpoint = torch.load(path, weights_only=False)
    if mode == "hand_midpoint_v1":
        checkpoint["configuration"]["task"].pop("coverage_contact_mode")
        torch.save(checkpoint, path)
        load_checkpoint(path, env)  # Missing historical field retains legacy meaning.
    env.config["task"]["coverage_contact_mode"] = (
        "dual_surface_witness_v1" if mode == "hand_midpoint_v1" else "hand_midpoint_v1"
    )
    with pytest.raises(ValueError, match="coverage contact mode"):
        load_checkpoint(path, env, require_same_assets=False)


def test_checkpoint_rejects_a_different_normal_contact_profile(object_bank, tmp_path):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["simulation"]["normal_contact_profile"] = "reference_rigid_v1"
    with pytest.raises(ValueError, match="normal contact profile"):
        load_checkpoint(path, env, require_same_assets=False)


def test_resolved_contact_checkpoint_rejects_a_different_timestep(object_bank, tmp_path):
    from boya_blind_grasp.learning import load_checkpoint
    from boya_blind_grasp.task import ObjectBank

    config = copy.deepcopy(object_bank.config)
    config["simulation"].update(
        integrator="discrete", normal_contact_profile="discrete_resolved_v1")
    bank = ObjectBank(tmp_path, config)
    env = CPUVectorTask(bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "resolved.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["task"].update(physics_dt=0.0005, policy_steps=168)
    with pytest.raises(ValueError, match="contact timestep"):
        load_checkpoint(path, env, require_same_assets=False)


def test_checkpoint_rejects_a_different_mesh_polygon_normal_mode(object_bank, tmp_path):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["simulation"]["mesh_polygon_normal_mode"] = "newell_v1"
    with pytest.raises(ValueError, match="mesh polygon normal mode"):
        load_checkpoint(path, env, require_same_assets=False)


def test_checkpoint_rejects_a_different_collision_kernel(object_bank, tmp_path):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    checkpoint = torch.load(path, weights_only=False)
    current = env.bank.metadata.get("warp_collision_kernel", "legacy")
    checkpoint["assets"]["warp_collision_kernel"] = (
        "legacy" if current == "support_v1" else "support_v1"
    )
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Warp collision kernel"):
        load_checkpoint(path, env)


@pytest.mark.parametrize("mode", ["stationary_v1", "pose_window_v1"])
def test_checkpoint_rejects_a_different_pose_acceptance_policy(object_bank, tmp_path, mode):
    from boya_blind_grasp.learning import load_checkpoint

    object_bank.config["task"]["settle_mode"] = mode
    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["task"]["settle_mode"] = (
        "pose_window_v1" if mode == "stationary_v1" else "stationary_v1"
    )
    with pytest.raises(ValueError, match="reset acceptance"):
        load_checkpoint(path, env)


@pytest.mark.parametrize("key,value,message", [
    ("integrator", "discrete", "physics integrator"),
    ("mimic_constraint_mode", "rigid_ratio_v1", "mimic constraints"),
])
def test_checkpoint_rejects_physics_modes_even_for_different_objects(
    object_bank, tmp_path, key, value, message
):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "physical_mode.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.config["simulation"][key] = value
    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, env, require_same_assets=False)


@pytest.mark.parametrize("key,value", [("gamma_low", .25), ("gamma_high", .75),
                                       ("engage_distance", .20),
                                       ("object_in_palm", [0., .06, .13])])
def test_checkpoint_rejects_changed_grasp_transition_settings(object_bank, tmp_path, key, value):
    from boya_blind_grasp.learning import load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    checkpoint = tmp_path / "teacher.pt"
    trainer.save(checkpoint)
    load_checkpoint(checkpoint, env)
    env.config["task"][key] = value
    with pytest.raises(ValueError, match="grasp transition or palm offset"):
        load_checkpoint(checkpoint, env, require_same_assets=False)
