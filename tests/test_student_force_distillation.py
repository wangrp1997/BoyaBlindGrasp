import copy
import os

import mujoco
import numpy as np
import pytest
import torch

from boya_blind_grasp.fingertip_force import (
    DeviceFingertipForce,
    StudentObservations,
    cpu_fingertip_force,
    observation_contract,
)
from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.student_distillation import (
    StudentDAgger,
    StudentReplay,
    initialize_student,
    read_student_checkpoint,
    state_fingerprint,
    write_student_checkpoint,
)


def loaded_tips():
    bodies = "".join(
        f'<body name="{finger}distal" pos="{i * 0.1} 0 .0199">'
        '<freejoint/><geom type="box" size=".02 .02 .02" mass=".1"/>'
        f'<site name="{finger}tip_frame" euler="0 1.5707963267948966 0"/>'
        '</body>' for i, finger in enumerate(("th", "ff", "mf", "rf", "lf")))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/>'
        '<option timestep=".001" cone="elliptic" iterations="100"/>'
        '<default><geom friction="1 .005 .0001" solref=".005 1"/></default>'
        '<worldbody><geom type="plane" size="2 2 .1"/>' + bodies +
        '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    for finger in ("th", "ff", "mf", "rf", "lf"):
        data.xfrc_applied[model.body(finger + "distal").id, 0] = .1
    for _ in range(800):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def test_native_fingertip_force_has_physical_sign_tangent_and_local_axes():
    model, data = loaded_tips()
    before = {key: getattr(data, key).copy() for key in
              ("qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")}
    force = cpu_fingertip_force(model, data)
    # Body contact force balances gravity (+world z) and applied +world x.
    # The sensor is rotated 90 degrees about y: local x=-world z, local z=world x.
    np.testing.assert_allclose(force, np.tile([-.981, 0, -.1], (5, 1)), atol=.005)
    for key, old in before.items():
        np.testing.assert_array_equal(getattr(data, key), old)
    # With no solved contacts there must be no fabricated signal.
    data.qpos[2::7] += 1
    mujoco.mj_forward(model, data)
    np.testing.assert_array_equal(cpu_fingertip_force(model, data), np.zeros((5, 3)))


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Explicit CUDA check")
def test_device_native_force_matches_same_solved_cpu_state_and_preserves_physics():
    from boya_blind_grasp.warp_backend import WarpPhysics

    model, data = loaded_tips()
    expected = cpu_fingertip_force(model, data)
    physics = WarpPhysics(model, data, worlds=2, contacts_per_world=64,
                          constraints_per_world=128)
    physics.mw.forward(physics.model, physics.data)
    sensor = DeviceFingertipForce(physics)
    before = {key: getattr(physics.data, key).numpy().copy() for key in
              ("qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")}
    result = sensor.read().cpu().numpy()
    np.testing.assert_allclose(result, np.stack([expected, expected]), atol=3e-4)
    for key, old in before.items():
        np.testing.assert_array_equal(getattr(physics.data, key).numpy(), old)
    assert not np.shares_memory(result[0], result[1])


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Explicit CUDA check")
def test_device_force_handles_both_contact_sides_worlds_and_excludes_non_tips():
    import warp as wp

    from boya_blind_grasp.fingertip_force_device import sum_tip_forces

    # Contact[0] has the tip on geom[0], contact[1] on geom[1]; sign must reverse.
    output = wp.zeros((2, 5), dtype=wp.vec3, device="cuda:0")
    wp.launch(sum_tip_forces, dim=4, device="cuda:0", inputs=[
        wp.array([3], dtype=int), wp.array([0, 1, 0, 1], dtype=int),
        wp.array([[0, 1], [1, 0], [1, 1], [0, 1]], dtype=wp.vec2i),
        wp.array([0, 1], dtype=int), wp.array([0, -1], dtype=int),
        wp.array([0, 1, 2, 3, 4], dtype=int),
        wp.array(np.tile(np.eye(3, dtype=np.float32), (2, 5, 1, 1)), dtype=wp.mat33),
        wp.array([[1, 2, 3, 999, 999, 999]] * 4, dtype=wp.spatial_vector), output,
    ])
    result = output.numpy()
    np.testing.assert_array_equal(result[0, 0], [-1, -2, -3])
    np.testing.assert_array_equal(result[1, 0], [1, 2, 3])
    np.testing.assert_array_equal(result[:, 1:], np.zeros((2, 4, 3)))


@pytest.fixture
def student_setup(object_bank, tmp_path):
    torch.set_num_threads(2)
    config = object_bank.config
    config["task"]["episode_seconds"] = .168
    config["dagger"].update(rollout_steps=3, updates_per_rollout=2,
                           batch_size=4, buffer_capacity=16)
    env = CPUVectorTask(object_bank, worlds=2, seed=3)
    teacher = TeacherPPO(env, allow_no_prior=True)
    teacher.progress.iterations = 2000  # A synthetic test model, not a training result.
    path = tmp_path / "teacher.pt"
    teacher.save(path)
    return env, path


def test_force_history_has_correct_width_order_scale_and_partial_reset(student_setup):
    env, _ = student_setup
    wrapper = StudentObservations(env, "fingertip_force", force_scale_n=10)
    values = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    wrapper.read_force = lambda: values
    observation = wrapper.reset()
    torch.testing.assert_close(observation["student_policy"][:, :160], observation["student"])
    assert observation["student_policy"].shape == (2, 235)
    expected = values.flatten(1) / 10
    torch.testing.assert_close(wrapper.force_history[:, 0], expected)
    torch.testing.assert_close(wrapper.force_history[:, -1], expected)
    action = torch.zeros(2, 17)
    action[:, :16] = torch.as_tensor(env.envs[0].open_pose)
    values += 10
    result = wrapper.step(action)[0]
    torch.testing.assert_close(wrapper.force_history[:, -1], values.flatten(1) / 10)
    torch.testing.assert_close(wrapper.force_history[:, -2], expected)
    before = wrapper.force_history[0].clone()
    values += 20
    wrapper.reset(torch.tensor([False, True]))
    torch.testing.assert_close(wrapper.force_history[0], before, rtol=0, atol=0)
    torch.testing.assert_close(wrapper.force_history[1, 0], values[1].flatten() / 10)
    torch.testing.assert_close(result["student_policy"][:, :160], result["student"])


def test_paired_models_start_with_same_proprioceptive_function():
    a = initialize_student(160, 17)
    b = initialize_student(235, 17)
    q = torch.randn(7, 160)
    force = torch.randn(7, 75) * 100
    torch.testing.assert_close(a(q), b(torch.cat((q, force), -1)), atol=2e-7, rtol=2e-6)
    assert not b.actor[0].weight[:, 160:].count_nonzero()


def test_force_only_excludes_joint_errors_teacher_privilege_and_uses_force_history(student_setup):
    env, _ = student_setup
    wrapper = StudentObservations(env, "force_only")
    obs = wrapper.reset()
    wrapper.force_history.copy_(torch.arange(150).reshape(2, 5, 15) / 100)
    feature = wrapper.augment(obs)["student_policy"].clone()
    assert feature.shape == (2, 75)
    for key in ("student", "teacher", "critic"):
        obs[key] = torch.full_like(obs[key], 12345)
    torch.testing.assert_close(wrapper.augment(obs)["student_policy"], feature, rtol=0, atol=0)
    wrapper.force_history[0, -1, 0] += 1
    assert wrapper.augment(obs)["student_policy"][0, 60] == feature[0, 60] + 1
    torch.testing.assert_close(wrapper.augment(obs)["student_policy"][1], feature[1],
                               rtol=0, atol=0)
    # Same downstream initialization and zero force columns as B at q=0.
    c = initialize_student(75, 0)
    b = initialize_student(235, 0)
    torch.testing.assert_close(c(feature), b(torch.cat((torch.zeros(2, 160), feature), -1)),
                               atol=2e-7, rtol=2e-6)


def test_force_only_rejects_mixed_student_checkpoint(student_setup, tmp_path):
    env, teacher = student_setup
    mixed = StudentDAgger(env, teacher, "fingertip_force")
    mixed.collect()
    checkpoint = tmp_path / "mixed.pt"
    mixed.save(checkpoint)
    pure = StudentDAgger(env, teacher, "force_only")
    with pytest.raises(ValueError, match="observation contract"):
        pure.resume(checkpoint)


@pytest.mark.parametrize("mode", ["proprio", "fingertip_force", "force_only"])
def test_student_drives_rollout_teacher_frozen_and_replay_supervises_score(student_setup, mode):
    env, teacher = student_setup
    trainer = StudentDAgger(env, teacher, mode, seed=9)
    frozen = state_fingerprint(trainer.teacher)
    before = state_fingerprint(trainer.student)
    steps = []

    def inspect(action, labels, feature):
        expected = decode_action(trainer.student(feature), trainer.env.finger_limits)
        torch.testing.assert_close(action, expected)
        steps.append(action.clone())
        assert feature.shape[-1] == {"proprio": 160, "fingertip_force": 235, "force_only": 75}[mode]

    collection = trainer.collect(before_step=inspect)
    assert len(steps) == 3
    assert trainer.replay.size == 6
    assert trainer.progress.episodes == 2
    assert torch.isfinite(trainer.actor_hidden).all()
    result = trainer.update()
    assert all(np.isfinite(v) for v in (*collection.values(), *result.values()))
    assert result["score_mse"] > 0
    assert state_fingerprint(trainer.teacher) == frozen
    assert trainer.teacher_unchanged()
    assert state_fingerprint(trainer.student) != before


@pytest.mark.parametrize("width", [75, 160, 235])
def test_replay_wrap_and_sampling_continuation(width):
    replay = StudentReplay(5, width, "cpu", 7)
    for offset, count in ((0, 3), (3, 4)):
        values = torch.arange(offset, offset + count, dtype=torch.float32)
        replay.append(values[:, None].expand(count, width), values[:, None].expand(count, 17))
    assert sorted(replay.history[:, 0].tolist()) == [2, 3, 4, 5, 6]
    restored = StudentReplay(5, width, "cpu", 999)
    restored.load_state_dict(copy.deepcopy(replay.state_dict()))
    a, b = replay.sample(19), restored.sample(19)
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["proprio", "fingertip_force", "force_only"])
def test_resume_preserves_optimizer_replay_rng_progress_and_next_update(
    student_setup, tmp_path, mode
):
    env, teacher = student_setup
    original = StudentDAgger(env, teacher, mode, seed=9)
    original.collect()
    original.update()
    path = tmp_path / "student.pt"
    original.save(path)
    restored = StudentDAgger(env, teacher, mode, seed=9)
    restored.resume(path)
    assert restored.progress == original.progress
    assert not restored.actor_hidden.count_nonzero()
    torch.testing.assert_close(restored.replay.history[:6], original.replay.history[:6])
    a, b = original.update(), restored.update()
    assert a == b
    for key, value in original.student.state_dict().items():
        torch.testing.assert_close(value, restored.student.state_dict()[key], rtol=0, atol=0)
    # The predecessor must remain readable when another verified latest is published.
    original.save(path)
    assert read_student_checkpoint(tmp_path / "student.previous.pt")["progress"]["iterations"] == 1
    assert read_student_checkpoint(path)["progress"]["iterations"] == 2
    path.write_bytes(b"\0" * path.stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        read_student_checkpoint(path)
    assert read_student_checkpoint(tmp_path / "student.previous.pt")["progress"]["iterations"] == 1


@pytest.mark.parametrize("change", ["observation", "teacher", "configuration", "replay"])
def test_resume_rejects_cross_condition_or_provenance_changes(student_setup, tmp_path, change):
    env, teacher = student_setup
    trainer = StudentDAgger(env, teacher, "proprio")
    trainer.collect()
    payload = trainer.checkpoint()
    if change == "observation":
        payload["observation_contract"] = observation_contract("fingertip_force")
        payload["interface"]["student_input"] = 235
        payload["model"] = initialize_student(235, 0).state_dict()
    elif change == "teacher":
        payload["teacher_sha256"] = "0" * 64
    elif change == "configuration":
        payload["configuration"]["task"]["height_weight"] += .1
    elif change == "replay":
        payload["replay"]["width"] = 235
    path = tmp_path / "wrong.pt"
    write_student_checkpoint(path, payload)
    with pytest.raises(ValueError):
        trainer.resume(path)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Explicit CUDA check")
@pytest.mark.parametrize("mode", ["fingertip_force", "force_only"])
def test_cuda_dagger_force_checkpoint_restores_adam_replay_and_next_update(
    object_bank, tmp_path, mode
):
    from boya_blind_grasp.warp_task import WarpTask

    torch.set_num_threads(2)
    object_bank.config["task"]["episode_seconds"] = .168
    object_bank.config["dagger"].update(rollout_steps=3, updates_per_rollout=2,
                                       batch_size=4, buffer_capacity=16)
    env = WarpTask(object_bank, worlds=2)
    teacher = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "teacher.pt"
    teacher.save(path)
    original = StudentDAgger(env, path, mode, seed=7)
    original.collect()
    original.update()
    checkpoint = tmp_path / "student.pt"
    original.save(checkpoint)
    restored = StudentDAgger(env, path, mode, seed=7)
    restored.resume(checkpoint)
    assert restored.progress == original.progress
    assert not restored.actor_hidden.count_nonzero()
    assert original.update() == restored.update()
    for key, value in original.student.state_dict().items():
        torch.testing.assert_close(value, restored.student.state_dict()[key], rtol=0, atol=0)
