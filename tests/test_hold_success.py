"""Controlled outcome checks, not demonstrations of a learned or physical grasp.

An object is placed at the unchanged elevated task goal once at setup. A constant
external force balances its weight; integration and all outcome logic stay native.
Moving the test goal for one action checks counter interruption independently of
transport. This fixture and its external support never enter training.
"""

import copy
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


@pytest.mark.parametrize("reward_profile", ["original", "lift_reward"])
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_elevated_object_hold_reward_and_two_second_success(
    object_bank, tmp_path, backend, interrupted, reward_profile
):
    if backend == "cuda" and os.environ.get("BOYA_TEST_CUDA") != "1":
        pytest.skip("Set BOYA_TEST_CUDA=1 for physical CUDA integration checks")
    config = copy.deepcopy(object_bank.config)
    if reward_profile == "lift_reward":
        profile = load_config("configs/lift_reward_formal.toml")
        for key in ("coverage_weight", "height_weight", "hold_weight"):
            config["task"][key] = profile["task"][key]
    config["task"].update(physics_dt=0.0005, policy_steps=168, hold_seconds=2.0)
    config["finger_drive"] = {"mode": "limited_velocity_v2"}
    bank = ObjectBank(tmp_path, config)
    rows = []
    if backend == "cpu":
        env = PaperTaskEnv(bank, evaluation=True)
        env.reset(variant=0, randomize=False)
        address, dof, body = env.index.object_qpos, env.index.object_dof, env.index.object_body
        original_goal = env.goal.copy()
        env.data.qpos[address:address + 3] = original_goal
        env.data.qvel[dof:dof + 6] = 0.0
        env.data.qfrc_applied[dof:dof + 3] = -env.model.body_mass[body] * env.model.opt.gravity
        mujoco.mj_forward(env.model, env.data)
        action = np.r_[env.open_pose, 0.0]

        def step():
            _, reward, terminated, truncated, info = env.step(action)
            return (float(reward), info["reward_terms"], bool(info["success"]),
                    int(env.hold_steps), bool(terminated), bool(truncated),
                    env.data.qpos[address:address + 3].copy())

        def move_goal(away):
            env.goal[:] = original_goal + [0.3 * away, 0.0, 0.0]
    else:
        import torch

        from boya_blind_grasp.warp_task import WarpTask

        env = WarpTask(bank, worlds=2, evaluation=True)
        env.reset(variant=0, randomize=False)
        address, dof, body = env.index.object_qpos, env.index.object_dof, env.index.object_body
        original_goal = env.goal[0].cpu().numpy().copy()
        env.qpos[:, address:address + 3] = env.goal
        env.qvel[:, dof:dof + 6] = 0.0
        balance = -env.reference.model.body_mass[body] * env.reference.model.opt.gravity
        env.applied_force[:, dof:dof + 3] = torch.tensor(balance, device=env.device)
        env.physics.mw.forward(env.physics.model, env.physics.data)
        action = torch.zeros((2, 17), device=env.device)
        action[:, :16] = torch.tensor(env.reference.open_pose, device=env.device)

        def step():
            _, reward, terminated, truncated, info = env.step(action)
            assert bool((env.hold_steps == env.hold_steps[0]).all())
            assert bool((info["success"] == info["success"][0]).all())
            return (float(reward[0]), {key: float(info[key][0]) for key in
                                     ("coverage", "height", "hold")},
                    bool(info["success"][0]), int(env.hold_steps[0]),
                    bool(terminated.any()), bool(truncated.any()),
                    env.qpos[0, address:address + 3].cpu().numpy().copy())

        def move_goal(away):
            env.goal[:] = torch.tensor(original_goal + [0.3 * away, 0.0, 0.0], device=env.device)

    def check(expected_steps, expected_success, near=True):
        reward, terms, success, held_steps, terminated, truncated, position = step()
        assert held_steps == expected_steps
        assert success == expected_success
        assert not terminated and not truncated
        assert terms["coverage"] == 0.0
        assert terms["height"] == pytest.approx(config["task"]["height_cap"], abs=2e-6)
        assert terms["hold"] == float(near)
        expected_reward = 0.084 * sum(
            terms[key] * config["task"][key + "_weight"] for key in terms)
        assert reward == pytest.approx(expected_reward, abs=2e-7)
        np.testing.assert_allclose(position, original_goal, atol=2e-5)
        rows.append({"hold_steps": held_steps, "hold_seconds": held_steps * 0.0005,
                     "success": success, "reward": reward, "terms": terms})

    if interrupted:
        for i in range(14):
            check((i + 1) * 168, False)
        move_goal(True)
        check(0, False, near=False)
        move_goal(False)
    for i in range(23):
        check((i + 1) * 168, False)
    check(24 * 168, True)
    # Success is latched, while the current hold counter and hold reward reset.
    move_goal(True)
    check(0, True, near=False)
    output = os.environ.get("BOYA_HOLD_AUDIT_DIR")
    if output:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        case = f"{backend}_{'interrupted' if interrupted else 'continuous'}_{reward_profile}"
        (directory / f"{case}.json").write_text(
            json.dumps({"backend": backend, "interrupted": interrupted,
                        "reward_profile": reward_profile,
                        "kind": "externally_supported_outcome_logic_test_not_grasp",
                        "hold_threshold_seconds": 2.0, "physics_dt": 0.0005,
                        "policy_dt": 0.084, "rows": rows}, indent=2) + "\n")
