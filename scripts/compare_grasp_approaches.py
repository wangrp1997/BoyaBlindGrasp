"""Same-state CPU comparison of fixed versus fitted arm poses.

Both branches receive the same object-specific scripted finger targets. The
only between-branch control change is the palm pose. This is a privileged
physical feasibility diagnostic, NOT the learned teacher or blind student.
Objects move only through ordinary simulation contact/gravity after reset.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
from compare_arm_reacquisition import restore_cpu
from run_cpu_grasp_baseline import contact_stats
from scipy.spatial.transform import Rotation

from boya_blind_grasp.control import velocity_reference_correction
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.grasp_planning import GraspGeometry, rotation_error
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def run(env, position, rotation, fingers, output):
    dt = env.task["physics_dt"]
    initial = env.data.xpos[env.index.object_body].copy()
    target_object = initial + [0, 0, .15]
    low, high = env.index.finger_limits.T
    closed = np.clip(fingers, low, high)
    opened = env.open_pose.copy()
    # Identical abduction/opposition in both branches; flexion opens for approach.
    for i, name in enumerate(FINGER_JOINTS):
        if name in ("THJ4", "THJ3") or name.endswith("J4"):
            opened[i] = closed[i]
    squeeze = closed.copy()
    for i, name in enumerate(FINGER_JOINTS):
        if name not in ("THJ4", "THJ3") and not name.endswith("J4"):
            squeeze[i] += .08
    squeeze = np.clip(squeeze, low, high)
    bounds = env.palm.limits[-2:]
    mimics = [(int(env.model.joint(c).qposadr[0]), int(env.model.joint(p).qposadr[0]))
              for c, p in MIMIC_JOINTS]
    rows, stages = [], []
    tick_count = longest = consecutive = 0
    max_overrun = max_mimic = max_speed = max_overlap = max_lift = 0.
    worst = None

    def segment(name, duration, goal, target_fingers, interpolate=True):
        nonlocal tick_count, longest, consecutive, max_overrun, max_mimic, max_speed
        nonlocal max_overlap, max_lift, worst
        start = env.data.site_xpos[env.index.palm_site].copy()
        start_fingers = env.finger_target.q.copy()
        for i in range(round(duration / dt)):
            alpha = (i + 1) / round(duration / dt) if interpolate else 1.
            alpha = alpha * alpha * (3 - 2 * alpha)
            desired = start + alpha * (goal - start)
            previous = env.palm_command.copy()
            env.palm_command = env.palm.command(env.data, previous, desired, rotation, dt)
            command = env.finger_target.step(start_fingers + alpha * (
                target_fingers - start_fingers), dt)
            env.data.ctrl[env.index.palm_act] = env.palm_command
            env.data.ctrl[env.index.finger_act] = command
            velocity_reference_correction(env.model, env.data, env.robot_act, env.robot_qpos,
                                          env.robot_dofs,
                                          np.r_[(env.palm_command - previous) / dt,
                                                env.finger_target.velocity])
            mujoco.mj_step(env.model, env.data)
            tick_count += 1
            wrist = env.data.qpos[env.index.palm_qpos[-2:]]
            overrun = max(0., float(np.maximum(bounds[:, 0] - wrist,
                                              wrist - bounds[:, 1]).max()))
            max_overrun = max(max_overrun, overrun)
            max_speed = max(max_speed, float(abs(
                env.data.qvel[env.index.palm_dofs[-2:]]).max()))
            max_mimic = max(max_mimic, max(abs(env.data.qpos[c] - env.data.qpos[p])
                                          for c, p in mimics))
            if overrun > np.deg2rad(.5):
                raise FloatingPointError("Physical wrist overrun exceeds existing tolerance")
            if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
                raise FloatingPointError("Nonfinite physical state")
            external = env.data.qfrc_applied[env.index.object_dof:env.index.object_dof + 6]
            if np.any(env.data.xfrc_applied) or np.any(external):
                raise AssertionError("No object force allowed in grasp execution")
            ho, ot, ht, gap = contact_stats(env)
            if -gap > max_overlap:
                max_overlap, worst = -gap, env.data.qpos.copy()
            obj = env.data.xpos[env.index.object_body].copy()
            lift = obj[2] - initial[2]
            max_lift = max(max_lift, float(lift))
            valid = (name in ("lift", "hold") and lift >= .10 and ot == 0 and ho > 0
                     and np.linalg.norm(obj - target_object) < .10)
            consecutive = consecutive + 1 if valid else 0
            longest = max(longest, consecutive)
            if tick_count % 20 == 0:
                rows.append({"time": tick_count * dt, "qpos": env.data.qpos.copy(),
                             "qvel": env.data.qvel.copy(), "phase": name,
                             "object": obj, "palm": env.data.site_xpos[env.index.palm_site].copy(),
                             "hand_object_contacts": ho, "hand_table_contacts": ht,
                             "object_table_contacts": ot, "hand_object_overlap": -gap})
        stages.append({"stage": name, "time": tick_count * dt,
                       "palm_error_mm": float(np.linalg.norm(
                           env.data.site_xpos[env.index.palm_site] - goal) * 1000),
                       "rotation_error_deg": float(np.rad2deg(np.linalg.norm(rotation_error(
                           rotation, env.data.site_xmat[env.index.palm_site].reshape(3, 3))))),
                       "object_displacement_mm": float(np.linalg.norm(
                           env.data.xpos[env.index.object_body] - initial) * 1000)})

    failure = None
    try:
        above = position + [0, 0, .10]
        segment("approach_above", 4., above, opened)
        segment("align_above", 1., above, opened, False)
        segment("descend", 2., position, opened)
        segment("align_grasp", 1., position, opened, False)
        segment("close", 2., position, closed)
        segment("squeeze", .6, position, squeeze)
        segment("lift", 3., position + [0, 0, .15], squeeze)
        segment("hold", 2.5, position + [0, 0, .15], squeeze, False)
    except (FloatingPointError, AssertionError) as error:
        failure = str(error)
    if rows:
        np.savez_compressed(output / "trajectory.npz",
                            **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    if worst is not None:
        np.save(output / "maximum_overlap_qpos.npy", worst)
    result = {"success": longest * dt >= 2., "failure": failure,
              "maximum_object_lift_mm": max_lift * 1000,
              "longest_valid_hold_seconds": longest * dt,
              "maximum_wrist_overrun_deg": float(np.rad2deg(max_overrun)),
              "maximum_wrist_speed_rad_s": max_speed,
              "maximum_mimic_error_rad": max_mimic,
              "maximum_hand_object_proxy_overlap_mm": max_overlap * 1000,
              "final_horizontal_displacement_mm": float(np.linalg.norm(
                  env.data.xpos[env.index.object_body, :2] - initial[:2]) * 1000),
              "stages": stages, "learned_policy": False,
              "object_forces_or_pose_writes_after_reset": False}
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/verified_support.toml"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["013_apple:1", "004_sugar_box:1",
                                                    "065-g_cups:0.8", "025_mug:1"])
    parser.add_argument("--yaw-degrees", nargs="+", type=float, default=[0., -60., 60.])
    parser.add_argument("--fit-evaluations", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for rel in ("scripts/compare_grasp_approaches.py", "scripts/compare_arm_reacquisition.py",
                "src/boya_blind_grasp/grasp_planning.py", "src/boya_blind_grasp/task.py",
                "src/boya_blind_grasp/control.py"):
        path = args.output / "source_at_run" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository_root() / rel, path)
    config = load_config(args.config)
    config["prior"]["path"] = ""  # Explicit geometric/scripted diagnostic.
    cases = [(s.split(":")[0], float(s.split(":")[1])) for s in args.cases]
    bank = ObjectBank(args.data_root, config, object_ids=sorted({o for o, _ in cases}),
                      scales=sorted({s for _, s in cases}))
    profile = json.loads(Path("configs/cpu_grasp_baseline.json").read_text())
    template = np.array([profile["grasp_fingers"][n] for n in FINGER_JOINTS])
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    report = {"scope": __doc__, "script_sha256": sha256(__file__), "results": []}
    for obj, scale in cases:
        started = time.monotonic()
        index = next(i for i, v in enumerate(bank.variants)
                     if v.object_id == obj and v.scale == scale)
        common = PaperTaskEnv(bank, evaluation=True)
        common.reset(variant=index, randomize=False)
        case = args.output / f"{obj}_{scale:g}"
        case.mkdir()
        geometry = GraspGeometry(common)
        plans = []
        for yaw in args.yaw_degrees:
            rotation = (Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                        @ common.reach_rotation)
            plan = geometry.fit(rotation, template, np.array(config["task"]["object_in_palm"]),
                                max_evaluations=args.fit_evaluations)
            plan["yaw_degrees"] = yaw
            plans.append(plan)
            (case / "plans.json").write_text(json.dumps(plans, indent=2) + "\n")
            print(obj, scale, "plan", yaw, json.dumps(plan), flush=True)
        # Retain failed feasibility results; do not remove their object from the report.
        selected = min(plans, key=lambda p: (not p["geometric_candidate"], p["cost"]))
        results = {}
        for mode in ("fixed", "fitted"):
            env = PaperTaskEnv(bank, evaluation=True)
            env.reset(variant=index, randomize=False)
            restore_cpu(common, env)
            np.testing.assert_array_equal(env.data.qpos, common.data.qpos)
            np.testing.assert_array_equal(env.data.qvel, common.data.qvel)
            output = case / mode
            output.mkdir()
            mujoco.mj_saveModel(env.model, str(output / "model.mjb"), None)
            position, rotation = (env.reach_position, env.reach_rotation) if mode == "fixed" else (
                np.asarray(selected["palm_position"]), np.asarray(selected["palm_rotation"]))
            result = run(env, position, rotation, np.array(selected["fingers"]), output)
            results[mode] = result
            print(obj, scale, mode, json.dumps(result), flush=True)
        report["results"].append({"object_id": obj, "scale": scale,
                                   "geometric_candidate": selected["geometric_candidate"],
                                   "selected_yaw_degrees": selected["yaw_degrees"],
                                   "same_preexecution_state": True,
                                   "same_finger_program_both_branches": True,
                                   "wall_seconds": time.monotonic() - started,
                                   "branches": results})
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
