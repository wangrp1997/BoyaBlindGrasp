"""From-reset wrist response against the local Boya MuJoCo reference stack.

Diagnostic only. The default robot file is unchanged and measured qvel is not
clipped. MuJoCo Warp 3.16 rejects noslip_iterations, so this comparison runs
the official CPU solver, which is where botyard-inhand enables that stack.
The wrist joints stay inside their existing hardware ranges. Output
directories must be empty.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from compare_wrist_inertia_damping import CLOSE, SPEED_LIMIT
from run_prior_pilot import OBJECTS

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, WRIST_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config

PHASES = (
    ("free_approach", 24, "open", 0.0),
    ("finger_contact", 24, "close", 0.0),
    ("loaded_return", 24, "close", 0.9),
)
REFERENCE = {
    "physics_dt": 0.0005,
    "policy_steps": 168,
    "geom_solref_timeconst": 0.003,
    "impratio": 10.0,
    "noslip_iterations": 5,
    "wrist_damping": 0.5,
    "wrist_kp": 40.0,
    "wrist_torque": 1.0,
}


def action_for(env, kind, score):
    if kind == "open":
        fingers = np.array(env.open_pose, dtype=float)
    else:
        fingers = np.array([CLOSE[name] for name in FINGER_JOINTS], dtype=float)
        low, high = env.index.finger_limits[:, 0], env.index.finger_limits[:, 1]
        fingers = np.clip(fingers, low, high)
    return np.r_[fingers, score]


def constraint_split(model, data, dof):
    count = int(data.nefc)
    if count <= 0:
        return {"contact": 0.0, "limit": 0.0, "equality": 0.0}
    width = int(model.nv)
    jacobian = np.reshape(np.asarray(data.efc_J[: count * width]), (count, width))
    torque = jacobian[:, dof] * np.asarray(data.efc_force[:count])
    kind = np.asarray(data.efc_type[:count])
    return {
        "contact": float(torque[(kind >= 5) & (kind <= 7)].sum()),
        "limit": float(torque[kind == 3].sum()),
        "equality": float(torque[kind == 0].sum()),
    }


def contact_gap(model, data, hand, object_geom):
    if int(data.ncon) <= 0:
        return None
    values = []
    for index in range(int(data.ncon)):
        left, right = (int(data.contact.geom[index, side]) for side in (0, 1))
        matched = (left == object_geom and hand[right]) or (right == object_geom and hand[left])
        if matched:
            values.append(float(data.contact.dist[index]))
    return min(values) if values else None


class PhaseTracker:
    def __init__(self, env, hand, object_geom):
        self.env, self.hand, self.object_geom = env, hand, object_geom
        self.dofs = [int(env.model.joint(name).dofadr[0]) for name in WRIST_JOINTS]
        self.qpos = [int(env.model.joint(name).qposadr[0]) for name in WRIST_JOINTS]
        self.limits = np.array(
            [env.model.jnt_range[env.model.joint(name).id] for name in WRIST_JOINTS]
        )
        self.mimic = [
            (int(env.model.joint(child).qposadr[0]), int(env.model.joint(parent).qposadr[0]))
            for child, parent in MIMIC_JOINTS
        ]
        self.reset()

    def reset(self):
        self.samples = self.fast = 0
        self.peak_speed = 0.0
        self.peak = None
        self.min_gap = None
        self.max_overrun = 0.0
        self.max_mimic = 0.0
        self.max_contact_torque = 0.0
        self.start_height = float(self.env.data.xpos[self.env.index.object_body, 2])

    def __call__(self, env):
        velocity = np.array([env.data.qvel[dof] for dof in self.dofs])
        angle = np.array([env.data.qpos[index] for index in self.qpos])
        overrun = np.maximum(self.limits[:, 0] - angle, angle - self.limits[:, 1])
        mimic = max(
            abs(env.data.qpos[child] - env.data.qpos[parent]) for child, parent in self.mimic
        )
        gap = contact_gap(env.model, env.data, self.hand, self.object_geom)
        self.samples += velocity.size
        self.fast += int(np.count_nonzero(np.abs(velocity) > SPEED_LIMIT))
        self.max_overrun = max(self.max_overrun, float(np.max(overrun)))
        self.max_mimic = max(self.max_mimic, float(mimic))
        if gap is not None:
            self.min_gap = gap if self.min_gap is None else min(self.min_gap, gap)
        axis = int(np.argmax(np.abs(velocity)))
        speed = float(abs(velocity[axis]))
        split = constraint_split(env.model, env.data, self.dofs[axis])
        self.max_contact_torque = max(self.max_contact_torque, abs(split["contact"]))
        if self.peak is None or speed > self.peak_speed:
            self.peak_speed = speed
            height = float(env.data.xpos[env.index.object_body, 2] - env.rest_height)
            self.peak = {
                "joint": WRIST_JOINTS[axis],
                "velocity_rad_s": float(velocity[axis]),
                "angle_rad": float(angle[axis]),
                "command_rad": float(env.data.ctrl[env.model.actuator(WRIST_JOINTS[axis]).id]),
                "actuator_torque_nm": float(env.data.qfrc_actuator[self.dofs[axis]]),
                "passive_torque_nm": float(env.data.qfrc_passive[self.dofs[axis]]),
                "contact_torque_nm": split["contact"],
                "limit_torque_nm": split["limit"],
                "equality_torque_nm": split["equality"],
                "object_height_increase_m": height,
            }

    def summary(self):
        height = float(self.env.data.xpos[self.env.index.object_body, 2])
        return {
            "samples": self.samples,
            "samples_above_3p14": self.fast,
            "maximum_absolute_velocity_rad_s": self.peak_speed,
            "maximum_overrun_deg": float(np.rad2deg(self.max_overrun)),
            "minimum_contact_distance_m": self.min_gap,
            "maximum_contact_torque_nm": self.max_contact_torque,
            "maximum_mimic_error_rad": self.max_mimic,
            "object_height_increase_m": height - self.env.rest_height,
            "height_increase_during_phase_m": height - self.start_height,
            "engaged": bool(self.env.engaged),
            "lift": bool(self.env.fsm.phase.name == "LIFT"),
            "peak": self.peak,
        }


def apply_branch(env, reference):
    model, task = env.model, env.task
    if reference:
        task["physics_dt"] = REFERENCE["physics_dt"]
        task["policy_steps"] = REFERENCE["policy_steps"]
        model.opt.timestep = REFERENCE["physics_dt"]
        model.opt.impratio = REFERENCE["impratio"]
        model.opt.noslip_iterations = REFERENCE["noslip_iterations"]
        model.geom_solref[:, 0] = REFERENCE["geom_solref_timeconst"]
        for name in WRIST_JOINTS:
            joint, actuator = model.joint(name), model.actuator(name)
            model.dof_damping[joint.dofadr[0]] = REFERENCE["wrist_damping"]
            model.actuator_gainprm[actuator.id, 0] = REFERENCE["wrist_kp"]
            model.actuator_biasprm[actuator.id, 1] = -REFERENCE["wrist_kp"]
            model.actuator_forcerange[actuator.id] = [
                -REFERENCE["wrist_torque"],
                REFERENCE["wrist_torque"],
            ]
            model.jnt_actfrcrange[joint.id] = [
                -REFERENCE["wrist_torque"],
                REFERENCE["wrist_torque"],
            ]
    else:
        task["physics_dt"] = env.original_task["physics_dt"]
        task["policy_steps"] = env.original_task["policy_steps"]
        model.opt.timestep = env.original_task["physics_dt"]
        model.opt.impratio = env.original_option["impratio"]
        model.opt.noslip_iterations = env.original_option["noslip_iterations"]
        model.geom_solref[:] = env.original_arrays["geom_solref"]
        model.dof_damping[:] = env.original_arrays["dof_damping"]
        model.actuator_gainprm[:] = env.original_arrays["gain"]
        model.actuator_biasprm[:] = env.original_arrays["bias"]
        model.actuator_forcerange[:] = env.original_arrays["forcerange"]
        model.jnt_actfrcrange[:] = env.original_arrays["actfrcrange"]


def identity(env):
    model = env.model
    wrists = [model.joint(name) for name in WRIST_JOINTS]
    actuators = [model.actuator(name) for name in WRIST_JOINTS]
    fingers = [model.actuator(name).id for name in ("THJ4", "FFJ3")]
    return {
        "physics_dt": float(model.opt.timestep),
        "policy_steps": int(env.task["policy_steps"]),
        "policy_period_s": float(env.policy_dt),
        "geom_solref_timeconst_min": float(model.geom_solref[:, 0].min()),
        "geom_solref_timeconst_max": float(model.geom_solref[:, 0].max()),
        "impratio": float(model.opt.impratio),
        "noslip_iterations": int(model.opt.noslip_iterations),
        "wrist_damping": [float(model.dof_damping[joint.dofadr[0]]) for joint in wrists],
        "wrist_kp": [float(model.actuator_gainprm[act.id, 0]) for act in actuators],
        "wrist_bias": [float(model.actuator_biasprm[act.id, 1]) for act in actuators],
        "wrist_torque": [model.actuator_forcerange[act.id].tolist() for act in actuators],
        "wrist_joint_torque": [model.jnt_actfrcrange[joint.id].tolist() for joint in wrists],
        "wrist_range": [model.jnt_range[joint.id].tolist() for joint in wrists],
        "finger_kp": [float(model.actuator_gainprm[index, 0]) for index in fingers],
        "finger_torque": [model.actuator_forcerange[index].tolist() for index in fingers],
    }


def expect(info, reference, original_ranges):
    if abs(info["policy_period_s"] - 0.084) > 1e-9:
        raise RuntimeError(f"Policy period changed: {info}")
    if reference:
        expected = REFERENCE
        if abs(info["physics_dt"] - expected["physics_dt"]) > 1e-12:
            raise RuntimeError(info)
        if info["noslip_iterations"] != expected["noslip_iterations"]:
            raise RuntimeError(info)
        if abs(info["impratio"] - expected["impratio"]) > 1e-6:
            raise RuntimeError(info)
        if abs(info["geom_solref_timeconst_max"] - expected["geom_solref_timeconst"]) > 1e-6:
            raise RuntimeError(info)
        if any(abs(value - expected["wrist_kp"]) > 1e-6 for value in info["wrist_kp"]):
            raise RuntimeError(info)
        if any(abs(value - expected["wrist_damping"]) > 1e-6 for value in info["wrist_damping"]):
            raise RuntimeError(info)
    else:
        if abs(info["physics_dt"] - 0.001) > 1e-12 or info["noslip_iterations"] != 0:
            raise RuntimeError(info)
        if abs(info["geom_solref_timeconst_max"] - 0.008) > 1e-6:
            raise RuntimeError(info)
    if info["wrist_range"] != original_ranges:
        raise RuntimeError(f"Wrist range changed: {info}")
    if any(abs(value - 10.0) > 1e-6 for value in info["finger_kp"]):
        raise RuntimeError(f"Finger gain changed: {info}")


def phase_summary(name, records):
    speeds = [row["maximum_absolute_velocity_rad_s"] for row in records]
    gaps = [
        row["minimum_contact_distance_m"]
        for row in records
        if row["minimum_contact_distance_m"] is not None
    ]
    return {
        "name": name,
        "worlds_completed": len(records),
        "maximum_absolute_velocity_rad_s": max(speeds) if speeds else None,
        "samples_above_3p14": sum(row["samples_above_3p14"] for row in records),
        "maximum_overrun_deg": max(row["maximum_overrun_deg"] for row in records)
        if records
        else None,
        "minimum_contact_distance_m": min(gaps) if gaps else None,
        "maximum_mimic_error_rad": max(row["maximum_mimic_error_rad"] for row in records)
        if records
        else None,
        "engaged_worlds": sum(row["engaged"] for row in records),
        "lift_worlds": sum(row["lift"] for row in records),
        "peak": max(records, key=lambda row: row["maximum_absolute_velocity_rad_s"])
        if records
        else None,
    }


def run_branch(env, reference, worlds, steps, hand, object_geom, original_ranges):
    apply_branch(env, reference)
    grouped = {name: [] for name, *_ in PHASES}
    failure = None
    for world in range(worlds):
        env.reset(variant=world, randomize=False)
        apply_branch(env, reference)
        if world == 0:
            info = identity(env)
            expect(info, reference, original_ranges)
        for name, count, pose, score in PHASES:
            if steps is not None:
                count = steps
            tracker = PhaseTracker(env, hand, object_geom)
            action = action_for(env, pose, score)
            completed = 0
            for _ in range(count):
                try:
                    env.step(action, observer=tracker)
                except (FloatingPointError, RuntimeError) as exc:
                    failure = {
                        "phase": name,
                        "world": world,
                        "policy_step": completed + 1,
                        "error": str(exc),
                    }
                    break
                completed += 1
            row = tracker.summary()
            row.update(
                world=world,
                completed_policy_steps=completed,
                variant=env.variant.object_id,
                scale=env.variant.scale,
            )
            grouped[name].append(row)
            if failure:
                break
        if failure:
            break
    phases = []
    for name, *_ in PHASES:
        phase = phase_summary(name, grouped[name])
        phases.append(phase)
        print(name, json.dumps(phase, default=str)[:700], flush=True)
        if not grouped[name]:
            break
    return {"identity": identity(env), "failure": failure, "phases": phases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--phase-steps", type=int, default=0)
    args = parser.parse_args()
    if args.worlds < 1:
        raise ValueError("Positive world count required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    args.output.mkdir(parents=True)
    config = load_config()
    config["prior"]["path"] = ""
    bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[0.8, 1.0, 1.2])
    env = PaperTaskEnv(bank, evaluation=True, seed=0)
    env.original_task = {
        "physics_dt": env.task["physics_dt"],
        "policy_steps": env.task["policy_steps"],
    }
    env.original_option = {
        "impratio": float(env.model.opt.impratio),
        "noslip_iterations": int(env.model.opt.noslip_iterations),
    }
    env.original_arrays = {
        "geom_solref": env.model.geom_solref.copy(),
        "dof_damping": env.model.dof_damping.copy(),
        "gain": env.model.actuator_gainprm.copy(),
        "bias": env.model.actuator_biasprm.copy(),
        "forcerange": env.model.actuator_forcerange.copy(),
        "actfrcrange": env.model.jnt_actfrcrange.copy(),
    }
    hand = np.zeros(env.model.ngeom, dtype=bool)
    bodies = set(env.index.contact_bodies)
    for geom in range(env.model.ngeom):
        hand[geom] = int(env.model.geom_bodyid[geom]) in bodies
    object_geom = int(env.model.geom("object_geom").id)
    original_ranges = [
        env.model.jnt_range[env.model.joint(name).id].tolist() for name in WRIST_JOINTS
    ]
    cases = {"current_cpu": False, "reference_stack": True}
    results = {}
    for name, reference in cases.items():
        print(f"[branch] {name}", flush=True)
        results[name] = run_branch(
            env,
            reference,
            args.worlds,
            args.phase_steps or None,
            hand,
            object_geom,
            original_ranges,
        )
        (args.output / "partial.json").write_text(json.dumps(results, indent=2) + "\n")
    report = {
        "kind": "cpu reference-stack wrist comparison",
        "engine": "mujoco cpu",
        "mujoco_version": mujoco.__version__,
        "warp_noslip": "MuJoCo Warp 3.16 raises NotImplementedError when noslip_iterations > 0",
        "defaults_changed": False,
        "qvel_clipped": False,
        "wrist_ranges_changed": False,
        "finger_gains_changed": False,
        "reference_source": "botyard-inhand/grasp/grasp_baseline.py and tendon-spin Boya scene",
        "reference": REFERENCE,
        "hardware_speed_description_rad_s": SPEED_LIMIT,
        "objects": OBJECTS,
        "scales": [0.8, 1.0, 1.2],
        "worlds": args.worlds,
        "evaluation": True,
        "randomized": False,
        "script_sha256": sha256(Path(__file__)),
        "results": results,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"wrote": str(args.output / "report.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
