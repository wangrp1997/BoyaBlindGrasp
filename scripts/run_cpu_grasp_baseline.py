"""Privileged CPU stage baseline: pregrasp, grasp, squeeze, vertical lift, hold.

This is an engineering reference, not the blind learned policy or a paper
reproduction result. Uses existing robot physics and 8-axis command integration;
no object forces, welding, state clipping or policy-time pose resets.
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.control import velocity_reference_correction
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def contact_stats(env):
    hand = set(env.index.contact_bodies)
    object_body = env.index.object_body
    table = env.model.geom("table").id
    ho = ot = ht = 0
    gap = 0.0
    for c in env.data.contact:
        a, b = int(c.geom1), int(c.geom2)
        ba, bb = int(env.model.geom_bodyid[a]), int(env.model.geom_bodyid[b])
        if (ba in hand and bb == object_body) or (bb in hand and ba == object_body):
            ho += 1
            gap = min(gap, float(c.dist))
        if (a == table and bb == object_body) or (b == table and ba == object_body):
            ot += 1
        if (a == table and bb in hand) or (b == table and ba in hand):
            ht += 1
    return ho, ot, ht, gap


def run_case(env, profile, output):
    dt = env.task["physics_dt"]
    open_q, grasp_q, squeeze_q = (np.array([profile[key][name] for name in FINGER_JOINTS])
                                 for key in ("open_fingers", "grasp_fingers", "squeeze_fingers"))
    low, high = env.index.finger_limits.T
    grasp_q, squeeze_q = np.clip(grasp_q, low, high), np.clip(squeeze_q, low, high)
    bounds = env.palm.limits[-2:]
    rows, stages = [], []
    maximum_violation = maximum_wrist_speed = maximum_mimic = 0.0
    maximum_height = 0.0
    longest = consecutive = 0
    reset_longest = reset_consecutive = 0
    phase = "warmup"
    initial_height = float(env.data.qpos[env.index.object_qpos + 2])
    goal_object = env.data.qpos[env.index.object_qpos:env.index.object_qpos + 3].copy()
    goal_object[2] += profile["lift_height_m"]
    rotation = env.data.site_xmat[env.index.palm_site].reshape(3, 3).copy()
    mimic_pairs = [(int(env.model.joint(c).qposadr[0]), int(env.model.joint(p).qposadr[0]))
                   for c, p in MIMIC_JOINTS]
    ticks = 0
    def tick(position, target):
        nonlocal ticks, consecutive, longest, reset_consecutive, reset_longest
        nonlocal maximum_violation, maximum_wrist_speed, maximum_mimic, maximum_height
        previous = env.palm_command.copy()
        env.palm_command = env.palm.command(env.data, previous, position, rotation, dt)
        fingers = env.finger_target.step(np.clip(target, low, high), dt)
        env.data.ctrl[env.index.palm_act] = env.palm_command
        env.data.ctrl[env.index.finger_act] = fingers
        velocity_reference_correction(
            env.model, env.data, env.robot_act, env.robot_qpos, env.robot_dofs,
            np.r_[(env.palm_command - previous) / dt, env.finger_target.velocity])
        mujoco.mj_step(env.model, env.data)
        ticks += 1
        wrist = env.data.qpos[env.index.palm_qpos[-2:]]
        violation = max(0.0, float(np.maximum(bounds[:, 0] - wrist, wrist - bounds[:, 1]).max()))
        maximum_violation = max(maximum_violation, violation)
        maximum_wrist_speed = max(maximum_wrist_speed, float(np.abs(
            env.data.qvel[env.index.palm_dofs[-2:]]).max()))
        maximum_mimic = max(maximum_mimic,
                            max(abs(env.data.qpos[c] - env.data.qpos[p]) for c, p in mimic_pairs))
        if violation > np.deg2rad(0.5):
            raise FloatingPointError(f"Wrist angle overrun {np.rad2deg(violation):.4f} degrees")
        if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
            raise FloatingPointError("Nonfinite physical state")
        if np.any(env.data.xfrc_applied) or np.any(
            env.data.qfrc_applied[env.index.object_dof:env.index.object_dof + 6]):
            raise AssertionError("Baseline must not apply object forces")
        ho, ot, ht, gap = contact_stats(env)
        obj = env.data.xpos[env.index.object_body].copy()
        height = float(obj[2] - initial_height)
        maximum_height = max(maximum_height, height)
        valid = (height >= profile["success_minimum_lift_m"] and ot == 0 and ho > 0
                 and np.linalg.norm(obj - goal_object) <= profile["success_relative_tolerance_m"])
        consecutive = consecutive + 1 if phase in ("lift", "hold") and valid else 0
        longest = max(longest, consecutive)
        if phase == "warmup":
            velocity = env.data.qvel[env.index.object_dof:env.index.object_dof + 6]
            quiet = (np.linalg.norm(velocity[:3]) <= env.task["settle_linear_speed"]
                     and np.linalg.norm(velocity[3:]) <= env.task["settle_angular_speed"])
            reset_consecutive = reset_consecutive + 1 if quiet else 0
            reset_longest = max(reset_longest, reset_consecutive)
        if ticks % 10 == 0:
            rows.append({"time": ticks * dt, "phase": phase,
                         "palm": env.data.site_xpos[env.index.palm_site].copy(),
                         "object": obj, "qpos": env.data.qpos.copy(),
                         "qvel": env.data.qvel.copy(), "ctrl": env.data.ctrl.copy(),
                         "hand_object_contacts": ho, "object_table_contacts": ot,
                         "hand_table_contacts": ht, "minimum_hand_object_distance": gap})

    def segment(name, duration, end_position, end_fingers):
        nonlocal phase
        phase = name
        start_position = env.data.site_xpos[env.index.palm_site].copy()
        start_fingers = env.finger_target.q.copy()
        steps = round(duration / dt)
        for step in range(steps):
            alpha = (step + 1) / steps
            alpha = alpha * alpha * (3 - 2 * alpha)
            tick(start_position + alpha * (end_position - start_position),
                 start_fingers + alpha * (end_fingers - start_fingers))
        stages.append({"phase": name, "end_time": ticks * dt,
                       "palm_target_error_m": float(np.linalg.norm(
                           env.data.site_xpos[env.index.palm_site] - end_position)),
                       "object_lift_m": float(env.data.qpos[env.index.object_qpos + 2]
                                              - initial_height)})

    def arrive(name, position, target):
        nonlocal phase
        phase = name
        quiet_steps = 0
        reached = False
        for _ in range(round(4.0 / dt)):
            tick(position, target)
            error = float(np.linalg.norm(env.data.site_xpos[env.index.palm_site] - position))
            quiet_steps = quiet_steps + 1 if error <= 0.001 else 0
            if quiet_steps * dt >= 0.1:
                reached = True
                break
        stages.append({"phase": name, "end_time": ticks * dt, "arrived": reached,
                       "palm_target_error_m": error})
        return reached

    initial_palm = env.data.site_xpos[env.index.palm_site].copy()
    segment("warmup", profile["warmup_seconds"], initial_palm, open_q)
    object_position = env.data.xpos[env.index.object_body].copy()
    reach = object_position - rotation @ profile.get("object_in_palm", env.task["object_in_palm"])
    pregrasp = reach + [0, 0, profile["pregrasp_clearance_m"]]
    segment("pregrasp", profile["pregrasp_seconds"], pregrasp, open_q)
    pregrasp_ready = arrive("pregrasp_align", pregrasp, open_q)
    segment("descend", profile["descend_seconds"], reach, open_q)
    grasp_ready = arrive("grasp_align", reach, open_q)
    # Keep the planned palm goal fixed while closing.
    closing_position = reach.copy()
    segment("grasp", profile["grasp_seconds"], closing_position, grasp_q)
    segment("squeeze", profile["squeeze_seconds"], closing_position, squeeze_q)
    lifted = closing_position + [0, 0, profile["lift_height_m"]]
    segment("lift", profile["lift_seconds"], lifted, squeeze_q)
    segment("hold", profile["hold_seconds"], lifted, squeeze_q)
    np.savez_compressed(output / "trajectory.npz",
                        **{name: np.array([r[name] for r in rows]) for name in rows[0]})
    result = {
        "object_id": env.variant.object_id, "scale": env.variant.scale,
        "success": bool(longest * dt >= profile["success_hold_seconds"]),
        "pregrasp_arrived": pregrasp_ready, "grasp_arrived": grasp_ready,
        "maximum_object_lift_m": maximum_height, "longest_valid_hold_seconds": longest * dt,
        "warmup_longest_velocity_hold_seconds": reset_longest * dt,
        "warmup_meets_original_velocity_hold": reset_longest * dt >= 0.2,
        "maximum_wrist_overrun_deg": float(np.rad2deg(maximum_violation)),
        "maximum_actual_wrist_speed_rad_s": maximum_wrist_speed,
        "maximum_mimic_error_rad": maximum_mimic, "stages": stages,
        "object_external_force_applied": False, "learned_policy": False,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=Path("configs/cpu_grasp_baseline.json"))
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--scales", nargs="+", type=float)
    parser.add_argument("--plan", action="store_true", help="Fit object-specific grasp geometry")
    parser.add_argument("--save-model", action="store_true",
                        help="Save model for trajectory replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profile = json.loads(args.profile.read_text())
    config = load_config()
    config["objects"]["ids"] = args.objects or profile["objects"]
    config["objects"]["scales"] = args.scales or profile["scales"]
    config["prior"]["path"] = ""
    config["pregrasp"] = profile["open_fingers"]
    config["task"]["settle_mode"], config["task"]["settle_seconds"] = "fixed", 0.0
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    started = time.monotonic()
    bank = ObjectBank(args.data_root, config)
    env = PaperTaskEnv(bank, evaluation=True)
    report = {"scope": __doc__, "backend": "mujoco_cpu", "learned_policy": False,
              "object_specific_geometry_planning": args.plan,
              "original_paper_environment": False, "mujoco_version": mujoco.__version__,
              "profile_sha256": sha256(args.profile), "script_sha256": sha256(__file__),
              "results": []}
    for index, variant in enumerate(bank.variants):
        out = args.output / f"{variant.object_id}_{variant.scale:g}"
        out.mkdir()
        env.reset(variant=index, randomize=False)
        if args.save_model:
            mujoco.mj_saveModel(env.model, str(out / "model.mjb"), None)
        try:
            case_profile = profile.copy()
            if args.plan:
                from plan_cpu_baseline_grasp import plan_grasp
                plan = plan_grasp(env, profile)
                (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
                if plan["minimum_nonexcluded_self_distance_mm"] < -1.0:
                    raise FloatingPointError("Planned nonexcluded self-penetration exceeds1mm")
                case_profile["object_in_palm"] = plan["object_in_palm"]
                case_profile["grasp_fingers"] = plan["grasp_fingers"]
                case_profile["squeeze_fingers"] = plan["grasp_fingers"].copy()
                case_profile["open_fingers"] = profile["open_fingers"].copy()
                for name in FINGER_JOINTS:
                    if name in ("THJ4", "THJ3") or name.endswith("J4"):
                        case_profile["open_fingers"][name] = plan["grasp_fingers"][name]
                    else:
                        case_profile["open_fingers"][name] = max(
                            profile["open_fingers"][name], plan["grasp_fingers"][name] - 0.20)
                        case_profile["squeeze_fingers"][name] += 0.10
            result = run_case(env, case_profile, out)
        except (FloatingPointError, AssertionError) as error:
            result = {"object_id": variant.object_id, "scale": variant.scale,
                      "success": False, "error": str(error)}
            (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        report["results"].append(result)
        report["wall_seconds"] = time.monotonic() - started
        print(json.dumps(result), flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
