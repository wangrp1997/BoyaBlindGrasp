"""Reproduce the Boya mimic-constraint timestep comparison (diagnostic only)."""

import json

import numpy as np

from boya_blind_grasp.env import BlindGraspEnv, TaskConfig, scripted_action
from boya_blind_grasp.robot import MIMIC_JOINTS

reports = []
for timestep, decimation in ((0.004, 21), (0.002, 42), (0.001, 84)):
    env = BlindGraspEnv(config=TaskConfig(physics_dt=timestep, policy_steps=decimation))
    for _ in range(12):
        env.step(scripted_action(env))
    errors = {
        child: float(
            env.data.qpos[env.model.joint(child).qposadr[0]]
            - env.data.qpos[env.model.joint(parent).qposadr[0]]
        )
        for child, parent in MIMIC_JOINTS
    }
    reports.append(
        {
            "physics_dt": timestep,
            "policy_dt": env.config.policy_dt,
            "duration": env.elapsed,
            "mimic_error_rad": errors,
            "max_abs_qvel_at_end": float(np.max(np.abs(env.data.qvel))),
            "warning_count": sum(int(w.number) for w in env.data.warning),
        }
    )
print(json.dumps(reports, indent=2))
