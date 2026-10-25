"""Observe palm conditioning and test target feasibility without changing defaults.

The dynamic case is the historical, untrained sugar-box script. The separate IK
checks assume perfect tracking and do not establish collision-free feasibility.
"""

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp import control
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, PALM_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from scripts.check_pregrasp import rotation_error_deg, run_case


def kinematics(env, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_kinematics(env.model, data)
    mujoco.mj_comPos(env.model, data)


def jacobian(env, data):
    jp = np.zeros((3, env.model.nv))
    jr = np.zeros_like(jp)
    mujoco.mj_jacSite(env.model, data, jp, jr, env.index.palm_site)
    return np.vstack((jp, jr))[:, env.index.palm_dofs]


def posture(env, data, command):
    jac = jacobian(env, data)
    q = data.qpos[env.index.palm_qpos]
    margin = np.minimum(q - env.palm.limits[:, 0], env.palm.limits[:, 1] - q)
    sv6, sv8 = np.linalg.svd(jac[:, :6], compute_uv=False), np.linalg.svd(jac, compute_uv=False)
    return {
        "joint_angles_deg": dict(zip(PALM_JOINTS, np.rad2deg(q).tolist(), strict=True)),
        "joint_margin_deg": dict(zip(PALM_JOINTS, np.rad2deg(margin).tolist(), strict=True)),
        "command_minus_actual_rad": (command - q).tolist(),
        "palm_position_m": data.site_xpos[env.index.palm_site].tolist(),
        "UR6_singular_values": sv6.tolist(),
        "eight_axis_singular_values": sv8.tolist(),
        "UR6_condition": float(sv6[0] / max(sv6[-1], 1e-12)),
        "eight_axis_condition": float(sv8[0] / max(sv8[-1], 1e-12)),
    }


def table_clearance(env, qpos):
    """Signed convex-geometry distance on a scratch state, without simulation."""
    data = mujoco.MjData(env.model)
    data.qpos[:] = qpos
    mujoco.mj_forward(env.model, data)
    palm = env.model.body("palm").id
    table = env.model.geom("table").id
    rows = []
    for geom in range(env.model.ngeom):
        body = int(env.model.geom_bodyid[geom])
        ancestor = body
        while ancestor and ancestor != palm:
            ancestor = int(env.model.body_parentid[ancestor])
        collides = env.model.geom_contype[geom] or env.model.geom_conaffinity[geom]
        if ancestor == palm and collides:
            rows.append({
                "body": env.model.body(body).name,
                "geom": env.model.geom(geom).name,
                "distance_m": float(mujoco.mj_geomDistance(
                    env.model, data, table, geom, 1.0, None
                )),
            })
    rows.sort(key=lambda row: row["distance_m"])
    return {"minimum_hand_table_distance_m": rows[0]["distance_m"], "closest": rows[:10]}


def with_palm_posture(env, qpos, result):
    qpos = qpos.copy()
    angles = result["final_posture"]["joint_angles_deg"]
    qpos[env.index.palm_qpos] = np.deg2rad([angles[name] for name in PALM_JOINTS])
    return qpos


def ideal_tracking_check(env, initial_qpos, position, rotation):
    """Run the existing bounded DLS with ideal tracking on a scratch MjData."""
    data = mujoco.MjData(env.model)
    kinematics(env, data, initial_qpos)
    # The recorded failure can start slightly beyond the physical description.
    # Project only this hypothetical IK initial guess, never a simulation state.
    command = np.clip(
        data.qpos[env.index.palm_qpos], env.palm.limits[:, 0], env.palm.limits[:, 1]
    )
    data.qpos[env.index.palm_qpos] = command
    advances = 0
    for _ in range(1500):
        kinematics(env, data, data.qpos.copy())
        p_error = np.linalg.norm(data.site_xpos[env.index.palm_site] - position)
        r_error = rotation_error_deg(
            data.site_xmat[env.index.palm_site].reshape(3, 3), rotation
        )
        if p_error < 0.001 and r_error < 0.5:
            break
        command = env.palm.command(data, command, position, rotation, 0.01)
        data.qpos[env.index.palm_qpos] = command
        advances += 1
    kinematics(env, data, data.qpos.copy())
    p_error = float(np.linalg.norm(data.site_xpos[env.index.palm_site] - position))
    r_error = rotation_error_deg(data.site_xmat[env.index.palm_site].reshape(3, 3), rotation)
    return {
        "kind": "kinematic_only_existing_DLS_with_perfect_tracking",
        "duration_s": advances * 0.01,
        "position_error_m": p_error,
        "orientation_error_deg": r_error,
        "position_tolerance_m": 0.001,
        "orientation_tolerance_deg": 0.5,
        "converged_to_tolerance": bool(p_error < 0.001 and r_error < 0.5),
        "collision_checked": False,
        "final_posture": posture(env, data, command),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-report", type=Path,
        default=Path("runs/wrist_fast_sugar_20261023/report.json"),
    )
    parser.add_argument("--failure-snapshot", type=Path)
    parser.add_argument("--failure-world", type=int, default=1477)
    parser.add_argument(
        "--mode",
        choices=(
            "baseline", "range_normalized_dls", "command_kinematics_dls",
            "bounded", "command_margin",
        ),
        default="baseline",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    recorded = json.loads(args.source_report.read_text())
    current = load_config()
    config = copy.deepcopy(recorded["configuration"])
    historical_comparison, current_comparison = copy.deepcopy(config), copy.deepcopy(current)
    for item in (historical_comparison, current_comparison):
        item["task"].pop("palm_ik_reference", None)
    if historical_comparison != current_comparison:
        raise ValueError("Historical physical/task config differs beyond the palm IK reference")
    if args.mode == "command_kinematics_dls":
        config["task"]["palm_ik_reference"] = "command"
    elif args.mode == "bounded":
        config["task"]["palm_ik_reference"] = "bounded"
    elif args.mode == "command_margin":
        config["task"]["palm_ik_reference"] = "command_margin"
    bank = ObjectBank(Path("datasets"), config, ["004_sugar_box"], [1.2])
    env = PaperTaskEnv(bank, evaluation=True)
    scale = np.ones(8)
    if args.mode == "range_normalized_dls":
        # One engineering hypothesis: equal normalized joint excursion in the
        # least-squares metric. Do not change gains, state, speed/range bounds,
        # task goals, fingers, score logic, or the number of controlled axes.
        span = np.diff(env.palm.limits, axis=1).ravel()
        scale = span / np.median(span[:6])
        original_dls = control.saturated_dls

        def normalized_dls(jac, twist, reference, lower, upper, damping):
            return scale * original_dls(
                jac * scale, twist, reference / scale, lower / scale, upper / scale, damping
            )

        control.saturated_dls = normalized_dls
    scratch = mujoco.MjData(env.model)
    metrics, states, commands = [], [], []
    checkpoints = {}

    def observe(current):
        kinematics(current, scratch, current.data.qpos)
        jac = jacobian(current, scratch)
        sv6 = np.linalg.svd(jac[:, :6], compute_uv=False)
        sv8 = np.linalg.svd(jac, compute_uv=False)
        q = current.data.qpos[current.index.palm_qpos]
        err = current.palm_command - q
        goal = (
            current.lift_position if current.fsm.phase.value == "lift" else current.reach_position
        )
        speed = jac @ current.data.qvel[current.index.palm_dofs]
        metrics.append([
            current.data.time, float(current.fsm.phase.value == "lift"),
            *scratch.site_xpos[current.index.palm_site], *speed[:3],
            float(abs(current.data.qvel[current.index.palm_dofs[-2:]]).max()),
            sv6[-1], sv8[-1], sv6[0] / max(sv6[-1], 1e-12),
            sv8[0] / max(sv8[-1], 1e-12), float(abs(err[:6]).max()),
            float(np.linalg.norm(scratch.site_xpos[current.index.palm_site] - goal)),
        ])
        states.append(current.data.qpos.copy())
        commands.append(current.palm_command.copy())
        for t in (0, 2, 3, 4, 4.032, 4.760, 5, 6.2):
            if str(t) not in checkpoints and current.data.time >= t - 1e-9:
                checkpoints[str(t)] = {
                    "time": current.data.time,
                    **posture(current, scratch, current.palm_command),
                }

    closing = np.array([recorded["closing_pose"]["targets"][n] for n in FINGER_JOINTS])
    case = run_case(
        env, 0, recorded["cases"][0]["seconds"], closing,
        recorded["close_at"], recorded["lift_at"], observer=observe,
    )
    values, qpos, cmd = np.asarray(metrics), np.asarray(states), np.asarray(commands)
    command_fk = []
    for time in (0, 2, 3, 4.032, 4.1, 4.760, 5):
        row = int(np.abs(values[:, 0] - time).argmin())
        planned_q = qpos[row].copy()
        planned_q[env.index.palm_qpos] = cmd[row]
        kinematics(env, scratch, planned_q)
        target = env.lift_position if values[row, 1] else env.reach_position
        command_fk.append({
            "time": float(values[row, 0]),
            "actual_palm_m": values[row, 2:5].tolist(),
            "command_FK_palm_m": scratch.site_xpos[env.index.palm_site].tolist(),
            "goal_m": target.tolist(),
            "command_FK_goal_error_m": float(np.linalg.norm(
                scratch.site_xpos[env.index.palm_site] - target
            )),
            "command_FK_orientation_error_deg": rotation_error_deg(
                scratch.site_xmat[env.index.palm_site].reshape(3, 3), env.reach_rotation
            ),
        })
    columns = [
        "time", "lift", "palm_x", "palm_y", "palm_z", "palm_vx", "palm_vy", "palm_vz",
        "max_wrist_speed", "UR6_sigma_min", "eight_axis_sigma_min", "UR6_condition",
        "eight_axis_condition", "UR_max_command_error", "active_goal_position_error",
    ]
    np.savez_compressed(
        args.output / "trace.npz", values=values, columns=np.array(columns),
        qpos=qpos, command=cmd,
    )
    ideal = {
        "home_to_reach": ideal_tracking_check(env, qpos[0], env.reach_position, env.reach_rotation),
        "home_to_lift": ideal_tracking_check(env, qpos[0], env.lift_position, env.reach_rotation),
        "contact_4s_to_lift": ideal_tracking_check(
            env, qpos[np.abs(values[:, 0] - 4.032).argmin()], env.lift_position, env.reach_rotation
        ),
    }
    clearance = {"home_open": table_clearance(env, qpos[0])}
    for name in ("home_to_reach", "home_to_lift"):
        clearance[f"{name}_open"] = table_clearance(
            env, with_palm_posture(env, qpos[0], ideal[name])
        )
    failure = None
    if args.failure_snapshot is not None:
        with np.load(args.failure_snapshot) as snap:
            world = args.failure_world
            initial = snap["data.qpos"][world].copy()
            command = snap["task.palm_command"][world].copy()
            rotation = snap["task.home_rotation"][world].copy()
            kinematics(env, scratch, initial)
            failure = {
                "world": world, "snapshot_sha256": sha256(args.failure_snapshot),
                "posture_before_failure": posture(env, scratch, command),
                "reach_goal_ideal_tracking": ideal_tracking_check(
                    env, initial, snap["task.reach_position"][world], rotation
                ),
            }
            ideal_reach = failure["reach_goal_ideal_tracking"]
            clearance["cup_actual_before_failure"] = table_clearance(env, initial)
            clearance["cup_target_recorded_fingers"] = table_clearance(
                env, with_palm_posture(env, initial, ideal_reach)
            )
            clearance["cup_target_open"] = table_clearance(
                env, with_palm_posture(env, qpos[0], ideal_reach)
            )
            nacon = int(snap["data.nacon"][0])
            selected = np.flatnonzero(snap["data.contact.worldid"][:nacon] == world)
            selected = selected[(snap["data.contact.efc_address"][selected] >= 0).any(axis=1)]
            contacts = []
            for contact in selected:
                geoms = snap["data.contact.geom"][contact]
                contacts.append({
                    "contact_index": int(contact),
                    "geom_ids": geoms.tolist(),
                    "bodies": [
                        env.model.body(int(env.model.geom_bodyid[int(g)])).name for g in geoms
                    ],
                    "distance_m": float(snap["data.contact.dist"][contact]),
                })
            failure["pre_step_contacts"] = {
                "scope": "saved active contacts before action, not peak millisecond forces",
                "nacon_all_worlds": nacon,
                "contacts": sorted(contacts, key=lambda row: row["distance_m"]),
            }
    report = {
        "kind": "untrained_script_configuration_diagnostic",
        "mode": args.mode,
        "diagnostic_configuration_matches_current_defaults": config == current,
        "physics_parameters_changed": False,
        "configuration": config,
        "diagnostic_dls_column_scale": scale.tolist(),
        "jacobian_units": (
            "raw world linear m and angular rad rows; condition is convention dependent"
        ),
        "source_report_sha256": sha256(args.source_report),
        "script_sha256": sha256(__file__),
        "peak_wrist_speed_rad_s": float(values[:, 8].max()),
        "peak_UR_command_error_rad": float(values[:, 13].max()),
        "peak_command_speed_per_axis_rad_s": (
            np.abs(np.diff(cmd, axis=0)).max(axis=0) / env.task["physics_dt"]
        ).tolist(),
        "peak_mimic_error_rad": max(
            float(np.abs(
                qpos[:, int(env.model.joint(child).qposadr[0])]
                - qpos[:, int(env.model.joint(parent).qposadr[0])]
            ).max())
            for child, parent in MIMIC_JOINTS
        ),
        "min_UR6_sigma_min": float(values[:, 9].min()),
        "min_eight_axis_sigma_min": float(values[:, 10].min()),
        "max_UR6_condition": float(values[:, 11].max()),
        "max_eight_axis_condition": float(values[:, 12].max()),
        "checkpoints": checkpoints, "ideal_tracking_checks": ideal,
        "command_kinematics_checkpoints": command_fk,
        "scratch_hand_table_clearance": clearance,
        "full_scale_failure_posture": failure,
        "case": {k: v for k, v in case.items() if k != "trace"},
        "trace_sha256": sha256(args.output / "trace.npz"),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        k: v for k, v in report.items() if k not in ("checkpoints", "case")
    }, indent=2))


if __name__ == "__main__":
    main()
