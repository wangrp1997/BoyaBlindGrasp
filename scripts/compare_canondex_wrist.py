"""Test identified CanonDex actuation differences on one frozen fault state.

Diagnostic branches only: no robot assets, task semantics or defaults change.
Armature changes use the installed MuJoCo Warp set_const API before restoring
the recorded data arrays; derived model inverse weights retain the new inertia.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from diagnose_wrist_dynamics import environment_from_snapshot, summarize

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, enable_wrist_trace, task_arrays
from boya_blind_grasp.robot import ARM_JOINTS, HAND_JOINTS, WRIST_JOINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    saved = TaskSnapshot.load(args.snapshot, "cuda:0")
    env = environment_from_snapshot(saved)
    saved.restore(env)
    trace = enable_wrist_trace(env)
    action = torch.tensor(
        np.load(args.snapshot.parent / "action.npy", allow_pickle=False), device=env.device
    )
    m = env.physics.model
    armature = wp.to_torch(m.dof_armature)
    original_armature = armature.clone()
    force_ranges = wp.to_torch(m.actuator_forcerange)
    original_force_ranges = force_ranges.clone()
    joints = [env.reference.model.joint(n).id for n in WRIST_JOINTS]
    hand_dofs = [
        env.reference.model.jnt_dofadr[i]
        for i in range(env.reference.model.njnt)
        if env.reference.model.joint(i).name.startswith(
            ("FAJ", "THJ", "FFJ", "MFJ", "RFJ", "LFJ")
        )
    ]
    cases = {
        "current_2ms_a": dict(timeconstant=0.002, armature=0.0),
        "current_2ms_b": dict(timeconstant=0.002, armature=0.0),
        "canondex_armature_2ms": dict(timeconstant=0.002, armature=0.0002),
        "canondex_armature_4ms": dict(timeconstant=0.004, armature=0.0002),
        "recorded_wrist_pd": dict(timeconstant=0.002, armature=0.0, servo="wrist"),
        "armature_recorded_wrist_pd": dict(timeconstant=0.002, armature=0.0002, servo="wrist"),
        "armature_recorded_hand_pd": dict(timeconstant=0.002, armature=0.0002, servo="hand"),
        "armature_recorded_robot_pd": dict(timeconstant=0.002, armature=0.0002, servo="robot"),
    }
    results = {}
    for name, setting in cases.items():
        saved.restore(env)
        armature.copy_(original_armature)
        force_ranges.copy_(original_force_ranges)
        if setting["armature"]:
            armature[:, hand_dofs] = setting["armature"]
            env.physics.mw.set_const(m, env.physics.data, restore=False)
            # Recomputing model constants mutates data/cache arrays. Restore
            # those arrays exactly, keeping the newly derived model constants.
            for key, destination in task_arrays(env).items():
                if key.startswith("data."):
                    destination.copy_(saved.values[key])
        wp.to_torch(m.jnt_solref)[:, joints, 0] = setting["timeconstant"]
        servo_scope = setting.get("servo")
        if servo_scope:
            if servo_scope != "wrist":
                wp.to_torch(m.dof_damping)[:, hand_dofs] = 0.0
            names = WRIST_JOINTS if servo_scope == "wrist" else HAND_JOINTS
            if servo_scope == "robot":
                names = ARM_JOINTS + names
            for joint_name in names:
                actuator_id = env.reference.model.actuator(joint_name).id
                dof = env.reference.model.joint(joint_name).dofadr[0]
                if joint_name in WRIST_JOINTS:
                    kp, kd, cap = 40.0, 0.5, 1.0
                elif joint_name in ARM_JOINTS:
                    axis = ARM_JOINTS.index(joint_name)
                    kp = (1320.0, 1320.0, 600.0, 216.0, 216.0, 216.0)[axis]
                    kd = (
                        72.6636085, 72.6636085, 34.64101615,
                        29.39387691, 29.39387691, 29.39387691,
                    )[axis]
                    cap = (330.0, 330.0, 150.0, 56.0, 56.0, 56.0)[axis]
                else:
                    kp, kd, cap = 10.0, 0.05, 0.3
                env.model_fields["actuator_gainprm"][:, actuator_id, 0] = kp
                env.model_fields["actuator_biasprm"][:, actuator_id, 1] = -kp
                env.model_fields["actuator_biasprm"][:, actuator_id, 2] = -kd
                wp.to_torch(m.dof_damping)[:, dof] = 0.0
                force_ranges[:, actuator_id, 0] = -cap
                force_ranges[:, actuator_id, 1] = cap
                slot = torch.where(env.robot_act == actuator_id)[0].item()
                env.robot_force_low[slot], env.robot_force_high[slot] = -cap, cap
        initial = {
            "qpos": env.qpos.clone(),
            "qvel": env.qvel.clone(),
            "dof_invweight0": wp.to_torch(m.dof_invweight0).clone(),
        }
        reason = None
        try:
            env.step(action)
        except FloatingPointError as exc:
            reason = str(exc)
        result, values = summarize(env, trace, reason)
        velocities = values[..., trace.names.index("velocity_after")]
        result.update(
            settings=setting,
            fraction_wrist_samples_above_3p14=float(np.mean(np.abs(velocities) > 3.14)),
            rms_actual_wrist_speed_rad_s=float(np.sqrt(np.mean(velocities**2))),
            source_fault_world_max_wrist_speed_rad_s=float(np.max(np.abs(velocities[:, 11]))),
        )
        np.savez_compressed(
            args.output / f"{name}.npz",
            trace=values,
            names=np.array(trace.names),
            qpos=env.qpos.cpu().numpy(),
            qvel=env.qvel.cpu().numpy(),
            **{f"initial_{key}": value.cpu().numpy() for key, value in initial.items()},
        )
        results[name] = result
        print(name, json.dumps(result), flush=True)
    report = dict(
        kind="CanonDex-inspired armature ablation; not engine or hardware parity",
        source_snapshot=str(args.snapshot),
        snapshot_sha256=sha256(args.snapshot),
        script_sha256=sha256(Path(__file__)),
        armature_source="../CanonDex/canondex/robots/ur16e_boya.py FINGER_ARMATURE=2e-4",
        wrist_dofs_active=True,
        defaults_changed=False,
        physics_dt=env.task["physics_dt"],
        policy_steps=env.task["policy_steps"],
        recompute_model_constants="mujoco_warp.set_const; then restore recorded data arrays",
        results=results,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
