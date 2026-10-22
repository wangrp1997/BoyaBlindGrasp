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


def test_ppo_updates_and_online_dagger_executes_student_and_resets_teacher(object_bank, tmp_path):
    torch.set_num_threads(2)
    config = object_bank.config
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
