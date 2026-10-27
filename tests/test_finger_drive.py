import copy
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.finger_drive import FingerDrive
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def blocked_motor_model():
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
    drive = FingerDrive(mode="voltage_motor_v1")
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


def motor_bank(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["finger_drive"] = {"mode": "voltage_motor_v1"}
    config["task"].update(physics_dt=0.0005, policy_steps=168, finger_speed=0.5)
    return ObjectBank(tmp_path, config)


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
def test_motor_cpu_warp_tracking_and_partial_reset(object_bank, tmp_path):
    import torch

    from boya_blind_grasp.warp_task import WarpTask

    bank = motor_bank(object_bank, tmp_path)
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


def test_motor_checkpoint_rejects_legacy_even_for_different_objects(object_bank, tmp_path):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    env = CPUVectorTask(object_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    bank = motor_bank(object_bank, tmp_path)
    motor = CPUVectorTask(bank, worlds=1)
    with pytest.raises(ValueError, match="diagnostic only"):
        TeacherPPO(motor, allow_no_prior=True)
    with pytest.raises(ValueError, match="finger drive"):
        load_checkpoint(path, motor, require_same_assets=False)
    # The CPU task's persistent command remains an angle, despite voltage ctrl.
    reference = PaperTaskEnv(bank, evaluation=True)
    np.testing.assert_equal(reference.finger_target.q, reference.open_pose)
