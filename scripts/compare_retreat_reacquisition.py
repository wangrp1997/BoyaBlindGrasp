"""Compare fixed, continuously tracked and retreat-first arm targets on CPU.

Same full physical/task state and one common diagnostic velocity impulse.
All branches receive identical constant open-finger commands with the existing
PCA blend. This isolates reacquisition, not grasp success or learned behavior.
The retreat candidate is not enabled in the running Warp training task.
"""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from compare_arm_reacquisition import restore_cpu
from run_cpu_grasp_baseline import contact_stats

from boya_blind_grasp.control import velocity_reference_correction
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.grasp_recovery import RetreatReacquire
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def run(env, mode, output, seconds):
    offset = env.object_estimate - env.reach_position
    controller = RetreatReacquire(env.object_estimate, offset)
    target = env.reach_position.copy()
    initial = env.data.xpos[env.index.object_body].copy()
    action = env.prior.project(env.open_pose) if env.prior else env.open_pose
    dt, period = env.task["physics_dt"], env.policy_dt
    rows, failure, max_overrun, max_overlap = [], None, 0., 0.
    bounds = env.palm.limits[-2:]
    robot_contacts = {}
    first_outside = None
    tick_count = 0
    table = env.model.geom("table").id
    top = env.model.geom_pos[table, 2] + env.model.geom_size[table, 2]
    # The one common input disturbance is the only direct velocity write.
    env.data.qvel[env.index.object_dof + 1] += 1.1
    for step in range(round(seconds / period)):
        position = env.data.xpos[env.index.object_body].copy()
        velocity = env.data.qvel[env.index.object_dof:env.index.object_dof + 3].copy()
        palm = env.data.site_xpos[env.index.palm_site].copy()
        valid = (np.isfinite(position).all() and position[2] >= top
                 and (abs(position[:2] - env.model.geom_pos[table, :2])
                      <= env.model.geom_size[table, :2]).all())
        stage = mode
        if mode == "tracked":
            if valid:
                target = position - offset
        elif mode == "retreat":
            target, _ = controller.update(palm, position, velocity, period, valid=valid)
            stage = controller.stage
        try:
            for _ in range(env.task["policy_steps"]):
                previous = env.palm_command.copy()
                env.palm_command = env.palm.command(env.data, previous, target,
                                                    env.reach_rotation, dt)
                command = env.finger_target.step(action, dt)
                env.data.ctrl[env.index.palm_act] = env.palm_command
                env.data.ctrl[env.index.finger_act] = command
                velocity_reference_correction(
                    env.model, env.data, env.robot_act, env.robot_qpos, env.robot_dofs,
                    np.r_[(env.palm_command - previous) / dt, env.finger_target.velocity])
                mujoco.mj_step(env.model, env.data)
                tick_count += 1
                for contact in env.data.contact:
                    a, b = [int(env.model.geom_bodyid[g]) for g in contact.geom]
                    if env.index.object_body not in (a, b):
                        continue
                    other = b if a == env.index.object_body else a
                    if other == 0:
                        continue
                    name = env.model.body(other).name
                    record = robot_contacts.setdefault(
                        name, {"contacts": 0, "first_s": tick_count * dt,
                               "minimum_distance_mm": 0.})
                    record["contacts"] += 1
                    record["minimum_distance_mm"] = min(
                        record["minimum_distance_mm"], float(contact.dist) * 1000)
                obj_xy = env.data.qpos[env.index.object_qpos:env.index.object_qpos + 2]
                if first_outside is None and (
                    abs(obj_xy - env.model.geom_pos[table, :2])
                    > env.model.geom_size[table, :2]
                ).any():
                    first_outside = tick_count * dt
                wrist = env.data.qpos[env.index.palm_qpos[-2:]]
                overrun = max(0., float(np.maximum(bounds[:, 0] - wrist,
                                                  wrist - bounds[:, 1]).max()))
                max_overrun = max(max_overrun, overrun)
                _, _, _, gap = contact_stats(env)
                max_overlap = max(max_overlap, -gap)
                if overrun > np.deg2rad(.5):
                    raise FloatingPointError("Wrist overrun exceeds unchanged tolerance")
                if np.any(env.data.xfrc_applied) or np.any(
                    env.data.qfrc_applied[env.index.object_dof:env.index.object_dof + 6]
                ):
                    raise AssertionError("Unexpected object force")
            mujoco.mj_forward(env.model, env.data)
            if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
                raise FloatingPointError("Nonfinite physical state")
        except (FloatingPointError, AssertionError) as error:
            failure = str(error)
            break
        position = env.data.xpos[env.index.object_body].copy()
        palm = env.data.site_xpos[env.index.palm_site].copy()
        rows.append({"time": (step + 1) * period, "qpos": env.data.qpos.copy(),
                     "qvel": env.data.qvel.copy(), "object": position, "palm": palm,
                     "target": target.copy(), "phase": stage,
                     "current_object_target_error": np.linalg.norm(palm - (position - offset))})
    if rows:
        np.savez_compressed(output / "trajectory.npz",
                            **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    final = env.data.xpos[env.index.object_body].copy()
    result = {"mode": mode, "failure": failure, "completed_seconds": len(rows) * period,
              "final_horizontal_displacement_mm": float(np.linalg.norm(
                  final[:2] - initial[:2]) * 1000),
              "final_current_target_error_mm": float(np.linalg.norm(
                  env.data.site_xpos[env.index.palm_site] - (final - offset)) * 1000),
              "maximum_hand_object_proxy_overlap_mm": max_overlap * 1000,
              "maximum_wrist_overrun_deg": float(np.rad2deg(max_overrun)),
              "retries": controller.retries if mode == "retreat" else 0,
              "final_stage": controller.stage if mode == "retreat" else mode,
              "events": controller.events if mode == "retreat" else [],
              "all_substep_robot_object_contacts": robot_contacts,
              "first_center_outside_table_s": first_outside,
              "learned_policy": False, "grasp_success_test": False}
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/verified_support.toml"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["013_apple:1", "065-g_cups:0.8",
                                                    "025_mug:1"])
    parser.add_argument("--seconds", type=float, default=8.4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = repository_root()
    for rel in ("scripts/compare_retreat_reacquisition.py", "scripts/compare_arm_reacquisition.py",
                "src/boya_blind_grasp/grasp_recovery.py", "src/boya_blind_grasp/task.py",
                "src/boya_blind_grasp/control.py"):
        path = args.output / "source_at_run" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, path)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    cases = [(s.split(":")[0], float(s.split(":")[1])) for s in args.cases]
    bank = ObjectBank(args.data_root, config, object_ids=sorted({o for o, _ in cases}),
                      scales=sorted({s for _, s in cases}))
    report = {"scope": __doc__, "same_preimpulse_state": True,
              "impulse_delta_v_m_s": [0., 1.1, 0.], "script_sha256": sha256(__file__),
              "results": []}
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    for obj, scale in cases:
        index = next(i for i, v in enumerate(bank.variants)
                     if v.object_id == obj and v.scale == scale)
        common = PaperTaskEnv(bank, evaluation=True)
        common.reset(variant=index, randomize=False)
        action = np.r_[common.open_pose, 0.]
        for _ in range(30):
            common.step(action)
        results = {}
        for mode in ("fixed", "tracked", "retreat"):
            env = PaperTaskEnv(bank, evaluation=True)
            env.reset(variant=index, randomize=False)
            restore_cpu(common, env)
            np.testing.assert_array_equal(env.data.qpos, common.data.qpos)
            np.testing.assert_array_equal(env.data.qvel, common.data.qvel)
            output = args.output / f"{obj}_{scale:g}" / mode
            output.mkdir(parents=True)
            mujoco.mj_saveModel(env.model, str(output / "model.mjb"), None)
            results[mode] = run(env, mode, output, args.seconds)
            print(obj, scale, json.dumps(results[mode]), flush=True)
        report["results"].append({"object_id": obj, "scale": scale, "branches": results})
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
