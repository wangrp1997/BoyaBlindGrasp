"""Independent physical checks for the separate CPU geometric baseline."""

import importlib.util
import json

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, repository_root
from boya_blind_grasp.task import PaperTaskEnv


def self_penetration(model, data, hand_bodies):
    mujoco.mj_forward(model, data)
    return max((-float(c.dist) for c in data.contact
                if int(model.geom_bodyid[c.geom1]) in hand_bodies
                and int(model.geom_bodyid[c.geom2]) in hand_bodies), default=0)


def test_geometry_planning_avoids_known_thumb_index_overlap_and_preserves_live_state(object_bank):
    pytest.importorskip("scipy")
    root = repository_root()
    spec = importlib.util.spec_from_file_location(
        "baseline_planner", root / "scripts/plan_cpu_baseline_grasp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    object_bank.config["task"].update(settle_mode="fixed", settle_seconds=0)
    env = PaperTaskEnv(object_bank, evaluation=True)
    profile = json.loads((root / "configs/cpu_grasp_baseline.json").read_text())
    bad = [-0.054786, 0.214613, 0.185861, 0.892055, -0.025564, 0.775486, 0.791649,
           0.019826, 0.720888, 0.756672, -0.077816, 0.584275, 0.769436,
           -0.041147, 0.751318, 0.727111]
    profile["grasp_fingers"] = dict(zip(FINGER_JOINTS, bad, strict=True))
    probe = mujoco.MjData(env.model)
    probe.qpos[:] = env.data.qpos
    probe.qpos[env.index.finger_qpos] = bad
    for child, parent in MIMIC_JOINTS:
        probe.qpos[env.model.joint(child).qposadr] = probe.qpos[env.model.joint(parent).qposadr]
    assert self_penetration(env.model, probe, env.index.contact_bodies) > 0.004
    before = {name: getattr(env.data, name).copy() for name in ("qpos", "qvel", "ctrl")}
    result = module.plan_grasp(env, profile)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(env.data, name), value)
    probe.qpos[env.index.finger_qpos] = [result["grasp_fingers"][name] for name in FINGER_JOINTS]
    for child, parent in MIMIC_JOINTS:
        probe.qpos[env.model.joint(child).qposadr] = probe.qpos[env.model.joint(parent).qposadr]
    assert self_penetration(env.model, probe, env.index.contact_bodies) < 0.001
