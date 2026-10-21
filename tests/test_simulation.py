import mujoco
import numpy as np

from boya_blind_grasp.cli import inspect
from boya_blind_grasp.env import BlindGraspEnv, TaskConfig, scripted_action
from boya_blind_grasp.robot import MIMIC_JOINTS


def test_assets_and_model_contract():
    report = inspect()
    assert report["actuators"] == 24
    assert report["mimic_constraints"] == 4
    assert report["student_observation_dim"] == 160
    assert report["policy_action_dim"] == 17


def test_two_wrist_jacobian_columns_match_finite_differences():
    env = BlindGraspEnv()
    jacp = np.zeros((3, env.model.nv))
    jacr = np.zeros_like(jacp)
    mujoco.mj_jacSite(env.model, env.data, jacp, jacr, env.index.palm_site)
    position = env.data.site_xpos[env.index.palm_site].copy()
    for name in ("FAJ3", "FAJ1"):
        joint = env.model.joint(name)
        assert np.linalg.norm(jacr[:, joint.dofadr[0]]) > 0.9
        perturbed = mujoco.MjData(env.model)
        perturbed.qpos[:] = env.data.qpos
        perturbed.qpos[joint.qposadr[0]] += 1e-6
        mujoco.mj_forward(env.model, perturbed)
        numerical = (perturbed.site_xpos[env.index.palm_site] - position) / 1e-6
        np.testing.assert_allclose(numerical, jacp[:, joint.dofadr[0]], atol=2e-6)


def test_dls_makes_kinematic_progress_with_active_wrists():
    env = BlindGraspEnv()
    initial = env.data.site_xpos[env.index.palm_site].copy()
    target = initial + [0.02, 0.02, -0.02]
    rotation = env.reach_rotation.copy()
    command = env.palm.command(env.data, env.palm_command, target, rotation, 0.01)
    assert np.linalg.norm(command[6:] - env.palm_command[6:]) > 1e-8
    env.data.qpos[env.index.palm_qpos] = command
    mujoco.mj_forward(env.model, env.data)
    assert np.linalg.norm(env.data.site_xpos[env.index.palm_site] - target) < np.linalg.norm(
        initial - target
    )


def test_dynamic_rollout_is_finite_and_uses_only_active_finger_history():
    env = BlindGraspEnv(config=TaskConfig(episode_seconds=1.0))
    first = env.history.observation().copy()
    for _ in range(12):
        obs, _, _, _, _ = env.step(scripted_action(env))
        assert obs.shape == (160,)
        assert np.all(np.isfinite(env.data.qpos))
        assert np.all(np.isfinite(obs))
    assert not np.array_equal(first, obs)
    assert sum(int(w.number) for w in env.data.warning) == 0
    for child, parent in MIMIC_JOINTS:
        difference = (
            env.data.qpos[env.model.joint(child).qposadr]
            - env.data.qpos[env.model.joint(parent).qposadr]
        )
        assert abs(difference[0]) < 0.03
