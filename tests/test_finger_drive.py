import copy
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.finger_drive import FingerDrive, implicit_velocity_torque
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def blocked_motor_model(mode="voltage_motor_v1"):
    """Tiny independent rotors against stops, followed by release of those stops."""
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/>'
        '<option timestep=".0005" integrator="discrete" gravity="0 0 0"/>'
        '<worldbody/><actuator/></mujoco>'
    )
    for i, name in enumerate(FINGER_JOINTS):
        body = ET.SubElement(root.find("worldbody"), "body", pos=f"{i * .1} 0 0")
        ET.SubElement(body, "joint", name=name, axis="0 0 1", range="-2 .02")
        ET.SubElement(body, "geom", type="sphere", size=".01", mass=".01")
        ET.SubElement(root.find("actuator"), "position", name=name, joint=name, kp="10")
    drive = FingerDrive(mode=mode)
    drive.configure_xml(root)
    return drive, mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def test_blocked_then_released_motor_retains_error_and_limits_free_response():
    drive, model = blocked_motor_model()
    data = mujoco.MjData(model)
    peak_speed = peak_force = 0.0
    blocked = None
    for step in range(4000):
        command = np.full(16, min(0.6, step * model.opt.timestep * 0.5))
        if step == 2000:
            blocked = data.qpos.copy()
            assert np.min(command - blocked) > 0.4
            assert np.max(abs(data.qfrc_constraint)) > 0.1
            model.jnt_limited[:] = False
        data.ctrl[:] = drive.voltage(command, data.qpos, np.full(16, 0.5))
        mujoco.mj_step(model, data)
        peak_speed = max(peak_speed, np.max(abs(data.qvel)))
        peak_force = max(peak_force, np.max(abs(data.actuator_force)))
    assert np.all(data.qpos > blocked + 0.4)
    assert peak_speed <= drive.no_load_speed
    assert peak_force <= drive.torque_limit
    assert np.all(np.isfinite(data.qpos))


def motor_bank(object_bank, tmp_path, mode="voltage_motor_v1"):
    config = copy.deepcopy(object_bank.config)
    config["finger_drive"] = {"mode": mode}
    config["task"].update(physics_dt=0.0005, policy_steps=168, finger_speed=0.5)
    return ObjectBank(tmp_path, config)


def test_velocity_pilot_has_a_hard_rollout_update_budget_and_labeled_checkpoint(
    object_bank, tmp_path
):
    import torch

    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO

    bank = motor_bank(object_bank, tmp_path, "limited_velocity_v2")
    bank.config["ppo"].update(rollout_steps=2, sequence_length=1, epochs=1, minibatch_worlds=2)
    env = CPUVectorTask(bank, worlds=2)
    trainer = TeacherPPO(env, allow_no_prior=True, finger_drive_pilot_updates=1)
    rollout = trainer.collect()
    # Repeated collection cannot bypass the bounded interaction budget.
    with pytest.raises(RuntimeError, match="rollout budget"):
        trainer.collect()
    trainer.update(rollout)
    with pytest.raises(RuntimeError, match="update budget"):
        trainer.update(rollout)
    trainer.save(tmp_path / "pilot.pt")
    saved = torch.load(tmp_path / "pilot.pt", weights_only=False)
    assert saved["finger_drive_pilot"] == {
        "updates_cap": 1, "transitions_cap": 4, "formal_training_accepted": False}


@pytest.mark.parametrize("mode,budget", [
    ("limited_velocity_v2", 5), ("limited_velocity_v2", -1),
    ("voltage_motor_v1", 1), ("bounded_velocity_v1", 1), ("position_v1", 1),
])
def test_pilot_does_not_enable_long_runs_or_other_rejected_drives(mode, budget):
    from types import SimpleNamespace

    from boya_blind_grasp.learning import TeacherPPO

    env = SimpleNamespace(config={"finger_drive": {"mode": mode}})
    with pytest.raises(ValueError, match="pilot|finger drive"):
        TeacherPPO(env, finger_drive_pilot_updates=budget)


def test_motor_identity_includes_external_servo_settings(object_bank, tmp_path):
    bank = motor_bank(object_bank, tmp_path)
    bank.config["finger_drive"]["position_gain"] = 9.0
    changed = ObjectBank(tmp_path, bank.config)
    assert bank.fingerprint != changed.fingerprint
    assert bank.metadata["finger_drive"] != changed.metadata["finger_drive"]
    assert "finger_drive" not in object_bank.metadata


@pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="CUDA check requested explicitly"
)
@pytest.mark.parametrize(
    "mode", ["voltage_motor_v1", "implicit_velocity_v1", "bounded_velocity_v1",
             "limited_velocity_v1", "limited_velocity_v2"]
)
def test_motor_cpu_warp_tracking_and_partial_reset(object_bank, tmp_path, mode):
    import torch

    from boya_blind_grasp.warp_task import WarpTask

    bank = motor_bank(object_bank, tmp_path, mode)
    env = WarpTask(bank, worlds=2, evaluation=True)
    cpu = env.reference
    env.reset(variant=0, randomize=False)
    cpu.reset(variant=0, randomize=False)
    # Exercise nonzero feedforward and tracking errors in free space.
    env.engaged[:] = True
    cpu.engaged = True
    action = np.r_[cpu.open_pose + 0.2, 0.0]
    for _ in range(8):
        gpu_obs, *_ = env.step(torch.as_tensor(action, device=env.device).repeat(2, 1))
        cpu_obs, *_ = cpu.step(action)
    np.testing.assert_allclose(env.qpos[0].cpu(), cpu.data.qpos, atol=1e-4)
    np.testing.assert_allclose(gpu_obs["student"][0].cpu(), cpu_obs["student"], atol=2e-4)
    np.testing.assert_allclose(env.finger_command[0].cpu(), cpu.finger_target.q, atol=2e-5)
    before = {name: getattr(env, name)[0].clone()
              for name in ("qpos", "qvel", "ctrl", "finger_command", "history_error")}
    env.reset(torch.tensor([False, True], device=env.device), variant=1, randomize=False)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name)[0], value, atol=0, rtol=0)
    torch.testing.assert_close(env.finger_command[1], env.open_pose, atol=0, rtol=0)
    assert float(env.ctrl[1, env.finger_act].abs().max()) == 0.0


@pytest.mark.parametrize(
    "mode", ["voltage_motor_v1", "implicit_velocity_v1", "bounded_velocity_v1",
             "limited_velocity_v1", "limited_velocity_v2"]
)
def test_motor_checkpoint_rejects_legacy_even_for_different_objects(object_bank, tmp_path, mode):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    bank = motor_bank(object_bank, tmp_path, mode)
    motor = CPUVectorTask(bank, worlds=1)
    with pytest.raises(ValueError, match="diagnostic only"):
        TeacherPPO(motor, allow_no_prior=True)
    with pytest.raises(ValueError, match="finger drive"):
        load_checkpoint(path, motor, require_same_assets=False)
    # The CPU task's persistent command remains an angle, despite voltage ctrl.
    reference = PaperTaskEnv(bank, evaluation=True)
    np.testing.assert_equal(reference.finger_target.q, reference.open_pose)


@pytest.mark.parametrize("inertia", [4e-7, 1.0])
@pytest.mark.parametrize("style", ["predictive", "limited"])
def test_braking_dissipates_energy_without_reversing_or_exceeding_torque(inertia, style):
    xml = f'''<mujoco><option timestep=".0005" integrator="discrete" gravity="0 0 0"/>
    <worldbody><body><inertial pos="0 0 0" mass="1"
    diaginertia="{inertia} {inertia} {inertia}"/><joint name="j" axis="0 0 1"/>
    </body></worldbody><actuator><general joint="j" gainprm="1" biastype="affine"
    forcerange="-10 10"/></actuator></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[:] = 10.0
    mujoco.mj_forward(model, data)
    previous = 10.0
    mass = np.zeros((1, 1))
    max_torque = 0.0
    for _ in range(2000):
        mujoco.mj_fullM(model, data, mass)
        if style == "predictive":
            data.ctrl[:] = implicit_velocity_torque(
                mass, np.array([0]), data.qvel, np.zeros(1), 3.0, model.opt.timestep, 10.0
            )
        else:
            drive = FingerDrive(mode="limited_velocity_v1")
            control, bias = drive.limited_velocity_control(np.zeros(1), data.qvel)
            data.ctrl[:] = control
            model.actuator_biasprm[:, 2] = bias
        mujoco.mj_step(model, data)
        assert -1e-14 <= data.qvel[0] <= previous + 1e-12
        previous = float(data.qvel[0])
        max_torque = max(max_torque, abs(float(data.actuator_force[0])))
    assert previous < 2.0
    assert max_torque <= 10.0
    if inertia == 1.0:
        assert max_torque >= 9.9  # Exercise the force budget, not an uncapped damper.


@pytest.mark.parametrize("style", ["predictive", "limited"])
def test_saturated_coupled_braking_does_not_inject_energy(style):
    xml = '''<mujoco><option timestep=".0005" integrator="discrete" gravity="0 0 0"/>
    <worldbody><body><joint name="a" type="slide" axis="1 0 0"/>
    <geom size=".01" mass="1"/><body><joint name="b" type="slide" axis="1 0 0"/>
    <geom size=".01" mass="1"/></body></body></worldbody>
    <actuator><general joint="a" gainprm="1" biastype="affine" forcerange="-.01 .01"/>
    <general joint="b" gainprm="1" biastype="affine" forcerange="-.01 .01"/>
    </actuator></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[:] = [10, -20]
    mujoco.mj_forward(model, data)
    mass = np.zeros((2, 2))
    previous_energy = np.inf
    peak_torque = 0.0
    for _ in range(100):
        mujoco.mj_fullM(model, data, mass)
        if style == "predictive":
            data.ctrl[:] = implicit_velocity_torque(
                mass, np.arange(2), data.qvel, np.zeros(2), 3.0, model.opt.timestep, 0.01
            )
        else:
            drive = FingerDrive(mode="limited_velocity_v1", torque_limit=0.01)
            control, bias = drive.limited_velocity_control(np.zeros(2), data.qvel)
            data.ctrl[:] = control
            model.actuator_biasprm[:, 2] = bias
        mujoco.mj_step(model, data)
        energy = float(data.qvel @ mass @ data.qvel / 2)
        assert energy <= previous_energy
        previous_energy = energy
        peak_torque = max(peak_torque, float(abs(data.actuator_force).max()))
    assert 0.0099 <= peak_torque <= 0.01


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="CUDA check")
def test_device_mass_prediction_and_torque_match_cpu(object_bank, tmp_path):
    import torch

    from boya_blind_grasp.warp_task import WarpTask

    bank = motor_bank(object_bank, tmp_path, "implicit_velocity_v1")
    env = WarpTask(bank, worlds=2, evaluation=True, capture_physics=False)
    env.reset(variant=0, randomize=False)
    cpu = env.reference
    env.qvel[:, env.robot_dofs[8:]] = 10.0
    env.finger_command[:] = env.open_pose + 0.5
    env.physics.mw.forward(env.physics.model, env.physics.data)
    env.finger_motor.apply(env)
    for world in range(2):
        cpu.data.qpos[:] = env.qpos[world].cpu()
        cpu.data.qvel[:] = env.qvel[world].cpu()
        mujoco.mj_forward(cpu.model, cpu.data)
        mass = np.zeros((cpu.model.nv, cpu.model.nv))
        mujoco.mj_fullM(cpu.model, cpu.data, mass)
        n = env.index.object_dof
        expected = implicit_velocity_torque(
            mass[:n, :n], env.index.finger_dofs, cpu.data.qvel[env.index.finger_dofs],
            env.finger_motor.velocity_request[world].cpu().numpy(),
            3.0, cpu.task["physics_dt"], 10.0,
        )
        # Native Warp computes CRB in float32. Separate its small physical-mass
        # difference from the controller's solve on the exact same input matrix.
        gpu_mass = env.finger_motor.mass[world].cpu().numpy().astype(float)
        mass_scale = np.sqrt(np.outer(np.diag(mass)[:n], np.diag(mass)[:n]))
        assert np.max(abs(gpu_mass - mass[:n, :n]) / mass_scale) < 3e-4
        same_mass = implicit_velocity_torque(
            gpu_mass, env.index.finger_dofs, cpu.data.qvel[env.index.finger_dofs],
            env.finger_motor.velocity_request[world].cpu().numpy(),
            3.0, cpu.task["physics_dt"], 10.0,
        )
        np.testing.assert_allclose(env.finger_motor.torque[world].cpu(), same_mass, atol=2e-5)
        np.testing.assert_allclose(
            env.finger_motor.torque[world].cpu(), expected, rtol=7e-4, atol=2e-6
        )
    assert float(env.finger_motor.velocity_request.abs().max()) <= 0.5
    assert float(env.ctrl[:, env.finger_act].abs().max()) <= 10.0
    torch.testing.assert_close(env.finger_command[0], env.open_pose + 0.5)


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("mode", ["bounded_velocity_v1", "limited_velocity_v1"])
def test_velocity_drive_retains_loaded_effort_and_releases_without_rebound(blocked, mode):
    drive, model = blocked_motor_model(mode)
    data = mujoco.MjData(model)
    if not blocked:
        model.jnt_limited[:] = False
        data.qfrc_applied[:] = -0.1  # Known opposing load, not state manipulation.
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    peak_speed = 0.0
    held_torque = None
    for step in range(2000):
        if step == 1000:
            held_torque = data.actuator_force.copy()
            if blocked:
                assert np.max(abs(data.qvel)) < 0.02
                assert np.min(held_torque) > 1.0
                model.jnt_limited[:] = False
            else:
                np.testing.assert_allclose(data.qvel, 0.5 - 0.1 / 3.0, atol=0.002)
                np.testing.assert_allclose(held_torque, 0.1, atol=0.002)
                data.qfrc_applied[:] = 0.0
        mujoco.mj_fullM(model, data, mass)
        if drive.limited_velocity:
            request = drive.velocity_request(np.full(16, 0.6), data.qpos,
                                             np.full(16, 0.5), 0.5)
            control, bias = drive.limited_velocity_control(request, data.qvel)
        else:
            control, bias = drive.velocity_control(
                mass, np.arange(16), data.qpos, data.qvel, np.full(16, 0.6),
                np.full(16, 0.5), 0.5, 1.0, model.opt.timestep,
            )
        model.actuator_biasprm[:, 2] = bias
        data.ctrl[:] = control
        mujoco.mj_step(model, data)
        peak_speed = max(peak_speed, float(abs(data.qvel).max()))
    assert peak_speed <= 0.501
    assert np.all(np.isfinite(data.qpos))


@pytest.mark.parametrize("blocked", [False, True])
def test_native_velocity_servo_preserves_position_error_under_load_and_bounds_recovery(blocked):
    drive, model = blocked_motor_model("limited_velocity_v2")
    data = mujoco.MjData(model)
    if blocked:
        # The isolated bench's stop is intentionally rigid. This does not alter
        # any Boya joint/contact parameters in the production model.
        model.jnt_solref[:] = [0.002, 1.0]
    else:
        model.jnt_limited[:] = False
        data.qfrc_applied[:] = -1.9
    mujoco.mj_forward(model, data)
    recovery_peak = 0.0
    for step in range(4000):
        if step == 2000:
            # The position command was integrated independently of measured q.
            assert np.min(0.5 - data.qpos) > 0.1
            if blocked:
                assert np.max(abs(data.qvel)) < 0.02
                assert np.min(data.actuator_force) > 3.0
                model.jnt_limited[:] = False
            else:
                assert np.min(data.qvel) > 0.45
                np.testing.assert_allclose(data.actuator_force, 1.9, atol=0.03)
                data.qfrc_applied[:] = 0.0
        command = np.full(16, 0.5 * step * model.opt.timestep)
        request = drive.velocity_request(command, data.qpos, np.full(16, 0.5), 0.5)
        _, bias = drive.limited_velocity_control(request, data.qvel)
        model.actuator_gainprm[:, 0] = -bias
        model.actuator_biasprm[:, 2] = bias
        data.ctrl[:] = request
        mujoco.mj_step(model, data)
        assert np.max(abs(data.actuator_force)) < drive.torque_limit
        if step >= 2000:
            recovery_peak = max(recovery_peak, float(abs(data.qvel).max()))
    assert 0.6 < recovery_peak <= 3.14
    assert np.max(abs(command - data.qpos)) < 0.025


@pytest.mark.parametrize("change", [
    {"mode": "limited_velocity_v1"}, {"velocity_gain": 4.0}, {"speed_limit": 6.28},
    {"position_gain": 20.0}, {"torque_limit": 20.0}, {"torque_reserve_fraction": 0.01},
    {"training_acceptance": "unknown"},
])
def test_formal_acceptance_rejects_other_drives_and_changed_parameters(change):
    settings = {"mode": "limited_velocity_v2", "training_acceptance": "load_release_hold_v1"}
    settings.update(change)
    with pytest.raises(ValueError, match="training acceptance"):
        FingerDrive.from_config({"finger_drive": settings})


def test_accepted_velocity_drive_can_train_beyond_pilot_and_records_admission(
    object_bank, tmp_path
):
    import torch

    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO
    from boya_blind_grasp.task import load_config

    candidate = load_config("configs/finger_limited_velocity_v2_candidate.toml")
    formal = load_config("configs/finger_limited_velocity_v2_formal.toml")
    without_admission = copy.deepcopy(formal)
    without_admission["finger_drive"].pop("training_acceptance")
    assert without_admission == candidate
    drive = FingerDrive.from_config(formal)
    assert drive.training_approved
    assert drive.metadata()["calibrated_hardware_model"] is False
    bank = motor_bank(object_bank, tmp_path, "limited_velocity_v2")
    bank.config["finger_drive"] = formal["finger_drive"].copy()
    bank = ObjectBank(tmp_path, bank.config)
    bank.config["ppo"].update(rollout_steps=1, sequence_length=1, epochs=1, minibatch_worlds=2)
    env = CPUVectorTask(bank, worlds=2)
    trainer = TeacherPPO(env, allow_no_prior=True)
    for _ in range(5):
        trainer.update(trainer.collect())
    assert trainer.progress.iterations == 5
    trainer.save(tmp_path / "accepted.pt")
    saved = torch.load(tmp_path / "accepted.pt", weights_only=False)
    assert "finger_drive_pilot" not in saved
    assert saved["finger_drive_training_acceptance"]["profile"] == "load_release_hold_v1"
    assert saved["finger_drive_training_acceptance"]["formal_training_accepted"] is True
