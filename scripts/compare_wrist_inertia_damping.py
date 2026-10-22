"""From-reset wrist response: inertia and passive damping, four branches.

Diagnostic only. The default robot, 2 ms limit and command-rate cap stay in
place. Branches do not clip measured joint velocity or change position gains.
Each branch resets before its own trajectory. Output directories must be empty.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from run_prior_pilot import OBJECTS

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import enable_wrist_trace
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, WRIST_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from boya_blind_grasp.warp_task import WarpTask

HAND_PREFIXES = ("FAJ", "THJ", "FFJ", "MFJ", "RFJ", "LFJ")
SPEED_LIMIT = 3.14
MARGIN = float(np.deg2rad(2.0))
TORQUE_FLOOR = 1e-3
PHASES = (
    ("free_approach", 24, "open", 0.0, "dls"),
    ("near_limit", 18, "open", 0.0, "limit"),
    ("return_from_limit", 18, "open", 0.0, "return"),
    ("finger_contact", 24, "close", 0.0, "dls"),
    ("loaded_return", 24, "close", 0.9, "dls"),
)
# One fixed closure used by every branch. It is not a learned or optimized grasp.
CLOSE = {
    "THJ4": -0.4,
    "THJ3": 0.5,
    "THJ2": 0.6,
    "THJ1": 0.4,
    "FFJ4": 0.0,
    "FFJ3": 1.1,
    "FFJ2": 0.9,
    "MFJ4": 0.0,
    "MFJ3": 1.1,
    "MFJ2": 0.9,
    "RFJ4": 0.0,
    "RFJ3": 1.1,
    "RFJ2": 0.9,
    "LFJ4": 0.0,
    "LFJ3": 1.1,
    "LFJ2": 0.9,
}


def hand_dofs(env):
    model = env.reference.model
    return [
        int(model.jnt_dofadr[i])
        for i in range(model.njnt)
        if model.joint(i).name.startswith(HAND_PREFIXES)
    ]


def action_for(env, kind, score):
    if kind == "open":
        fingers = env.open_pose
    else:
        ordered = torch.tensor([CLOSE[name] for name in FINGER_JOINTS], device=env.device)
        fingers = ordered.clamp(env.finger_limits[:, 0], env.finger_limits[:, 1])
    score_column = torch.full((env.worlds, 1), score, device=env.device)
    return torch.cat((fingers.expand(env.worlds, 16), score_column), dim=1)


def install_palm(env, mode, saved):
    original = env._paper_palm_velocity

    def velocity(goal):
        if mode == "dls":
            return original(goal)
        if mode == "limit":
            output = torch.zeros((env.worlds, 8), device=env.device)
            lower = env.palm_limits[-2:, 0]
            output[:, -2:] = (lower - env.palm_command[:, -2:]).clamp(-0.5, 0.5)
            return output
        delta = saved - env.palm_command
        return delta.clamp(-env.palm_speed, env.palm_speed)

    env.palm_velocity = velocity


def contact_gap(env, hand, object_geom):
    data = env.physics.data
    count = int(wp.to_torch(data.nacon)[0])
    if count <= 0:
        return {"min_distance_m": None, "penetrating_contacts": 0, "contacts": 0}
    distance = wp.to_torch(data.contact.dist)[:count]
    world = wp.to_torch(data.contact.worldid)[:count].long()
    geom = wp.to_torch(data.contact.geom)[:count].reshape(count, 2).long()
    valid = (world >= 0) & (world < env.worlds) & (geom[:, 0] >= 0) & (geom[:, 1] >= 0)
    left, right = geom[:, 0].clamp(0, hand.numel() - 1), geom[:, 1].clamp(0, hand.numel() - 1)
    pair = valid & (
        ((geom[:, 0] == object_geom) & hand[right]) | ((geom[:, 1] == object_geom) & hand[left])
    )
    if not bool(pair.any()):
        return {"min_distance_m": None, "penetrating_contacts": 0, "contacts": 0}
    values = distance[pair]
    return {
        "min_distance_m": float(values.min()),
        "penetrating_contacts": int((values < 0).sum()),
        "contacts": int(pair.sum()),
    }


def apply_branch(env, setting, originals, dofs, wrist_dofs):
    model = env.physics.model
    armature = wp.to_torch(model.dof_armature)
    damping = wp.to_torch(model.dof_damping)
    armature.copy_(originals["armature"])
    damping.copy_(originals["damping"])
    if setting["armature"]:
        armature[:, dofs] = setting["armature"]
    # Recompute inverse inertia for the armature actually installed, including zero.
    env.physics.mw.set_const(model, env.physics.data, restore=False)
    for name in ("eq_data", "actuator_gainprm", "actuator_biasprm"):
        wp.to_torch(getattr(model, name)).copy_(originals[name])
    damping.copy_(originals["damping"])
    if setting["wrist_damping"] is not None:
        damping[:, wrist_dofs] = setting["wrist_damping"]


def branch_check(env, setting, originals, dofs, wrist_dofs):
    model = env.physics.model
    armature = wp.to_torch(model.dof_armature)[0, dofs]
    damping = wp.to_torch(model.dof_damping)[0, wrist_dofs]
    inverse = wp.to_torch(model.dof_invweight0)[0, dofs]
    base = originals["inverse"][0, dofs]
    solref = wp.to_torch(model.jnt_solref)[0, env.wrist_trace.joints, 0]
    return {
        "hand_armature_min": float(armature.min()),
        "hand_armature_max": float(armature.max()),
        "wrist_damping": [float(value) for value in damping],
        "solref_timeconst": [float(value) for value in solref],
        "hand_invweight_ratio_min": float((inverse / base).min()),
        "hand_invweight_ratio_max": float((inverse / base).max()),
        "requested": setting,
    }


def summarize_phase(env, phase, before_height, hand, object_geom):
    trace = env.wrist_trace
    gap = contact_gap(env, hand, object_geom)
    values = trace.values
    names = trace.names
    velocity = values[..., names.index("velocity_after")]
    angle = values[..., names.index("q_after")]
    command = values[..., names.index("command")]
    limit = values[..., names.index("limit_torque")].abs()
    contact = values[..., names.index("contact_torque")].abs()
    bounds = env.palm_limits[-2:]
    near = (
        (angle < bounds[:, 0] + MARGIN)
        | (angle > bounds[:, 1] - MARGIN)
        | (limit > TORQUE_FLOOR)
    )
    touching = contact > TORQUE_FLOOR
    free = ~near & ~touching
    height = env.object_position[:, 2] - env.rest_height
    lifted = (height > 0.02)[None, :, None] & env.phase[None, :, None]
    loaded = touching & lifted
    peak = velocity.abs().argmax()
    step, world, axis = [int(part) for part in np.unravel_index(int(peak), velocity.shape)]
    sample = {
        name: float(values[step, world, axis, index]) for index, name in enumerate(names)
    }
    fast = velocity.abs() > SPEED_LIMIT
    overrun = torch.maximum(bounds[:, 0] - angle, angle - bounds[:, 1])
    return {
        "phase": phase,
        "maximum_absolute_velocity_rad_s": float(velocity.abs().max()),
        "samples_above_3p14": int(fast.sum()),
        "samples": int(velocity.numel()),
        "free_samples_above_3p14": int((fast & free).sum()),
        "limit_samples_above_3p14": int((fast & near).sum()),
        "contact_samples_above_3p14": int((fast & touching).sum()),
        "loaded_samples_above_3p14": int((fast & loaded).sum()),
        "peak": sample,
        "peak_world": world,
        "peak_joint": WRIST_JOINTS[axis],
        "peak_substep": step,
        "peak_near_limit": bool(near[step, world, axis]),
        "peak_contact": bool(touching[step, world, axis]),
        "maximum_overrun_deg": float(torch.rad2deg(overrun.clamp(min=0).max())),
        "maximum_tracking_error_rad": float((angle - command).abs().max()),
        "maximum_mimic_error_rad": float(trace.mimic_error.max()),
        "maximum_limit_torque_nm": float(limit.max()),
        "maximum_contact_torque_nm": float(contact.max()),
        "maximum_equality_torque_nm": float(
            values[..., names.index("equality_torque")].abs().max()
        ),
        "object_height_increase_m": float(height.max()),
        "height_increase_since_phase_start_m": float((height - before_height).max()),
        "engaged_worlds": int(env.engaged.sum()),
        "lift_worlds": int(env.phase.sum()),
        "contact": gap,
        "constraint_rows_max": int(wp.to_torch(env.physics.data.nefc).max()),
        "detected_contacts": int(wp.to_torch(env.physics.data.nacon)[0]),
        "jacobian_nnz_excess": int(trace.jacobian_nnz_excess),
    }


def run_branch(env, setting, originals, dofs, wrist_dofs, steps, hand, object_geom):
    apply_branch(env, setting, originals, dofs, wrist_dofs)
    variants = torch.arange(env.worlds, device=env.device) % len(env.bank.variants)
    env.reset(variant=variants, randomize=False)
    identity = branch_check(env, setting, originals, dofs, wrist_dofs)
    saved_command = env.palm_command.clone()
    phases, failure = [], None
    for name, count, pose, score, mode in PHASES:
        if steps is not None:
            count = steps
        install_palm(env, mode, saved_command)
        action = action_for(env, pose, score)
        before_height = env.object_position[:, 2] - env.rest_height
        records = []
        for index in range(count):
            try:
                env.step(action)
            except (FloatingPointError, RuntimeError) as exc:
                failure = {"phase": name, "policy_step": index + 1, "error": str(exc)}
                records.append(summarize_phase(env, name, before_height, hand, object_geom))
                break
            records.append(summarize_phase(env, name, before_height, hand, object_geom))
        if name == "free_approach" and records:
            saved_command = env.palm_command.clone()
        phases.append(
            {
                "name": name,
                "completed_policy_steps": len(records),
                "maximum_absolute_velocity_rad_s": max(
                    row["maximum_absolute_velocity_rad_s"] for row in records
                ) if records else None,
                "samples_above_3p14": sum(row["samples_above_3p14"] for row in records),
                "free_samples_above_3p14": sum(
                    row["free_samples_above_3p14"] for row in records
                ),
                "limit_samples_above_3p14": sum(
                    row["limit_samples_above_3p14"] for row in records
                ),
                "contact_samples_above_3p14": sum(
                    row["contact_samples_above_3p14"] for row in records
                ),
                "loaded_samples_above_3p14": sum(
                    row["loaded_samples_above_3p14"] for row in records
                ),
                "maximum_overrun_deg": (
                    max(row["maximum_overrun_deg"] for row in records) if records else None
                ),
                "maximum_mimic_error_rad": (
                    max(row["maximum_mimic_error_rad"] for row in records) if records else None
                ),
                "minimum_contact_distance_m": min(
                    (
                        row["contact"]["min_distance_m"]
                        for row in records
                        if row["contact"]["min_distance_m"] is not None
                    ),
                    default=None,
                ),
                "peak": (
                    max(records, key=lambda row: row["maximum_absolute_velocity_rad_s"])
                    if records
                    else None
                ),
            }
        )
        print(name, json.dumps(phases[-1]["peak"], default=str)[:500], flush=True)
        if failure:
            break
    env.palm_velocity = env._paper_palm_velocity
    return {"identity": identity, "failure": failure, "phases": phases}


def cpu_short_step(bank):
    """One policy step, one world, current model. Not a bitwise reproduction claim."""
    cpu = PaperTaskEnv(bank, evaluation=True, seed=0)
    cpu.reset(variant=0, randomize=False)
    gpu = WarpTask(bank, worlds=1, seed=0, evaluation=True, capture_physics=False)
    gpu.reset(variant=torch.zeros(1, dtype=torch.long, device=gpu.device), randomize=False)
    fingers = np.array(cpu.open_pose, dtype=np.float32)
    cpu_action = np.r_[fingers, 0.0]
    gpu_action = torch.tensor(cpu_action, device=gpu.device).view(1, 17)
    cpu.step(cpu_action)
    gpu.step(gpu_action)
    return {
        "policy_steps": 1,
        "worlds": 1,
        "max_abs_qpos": float(np.max(np.abs(gpu.qpos[0].cpu().numpy() - cpu.data.qpos))),
        "max_abs_qvel": float(np.max(np.abs(gpu.qvel[0].cpu().numpy() - cpu.data.qvel))),
        "scope": "same nominal reset and open-hand action; GPU contact is not bitwise identical",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument(
        "--phase-steps",
        type=int,
        default=0,
        help="Override every phase; 0 uses the full schedule",
    )
    parser.add_argument("--skip-cpu", action="store_true")
    args = parser.parse_args()
    if args.worlds < 1:
        raise ValueError("Positive world count required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    config = load_config()
    config["prior"]["path"] = ""
    bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[0.8, 1.0, 1.2])
    env = WarpTask(
        bank, worlds=args.worlds, seed=0, evaluation=True, capture_physics=False
    )
    env._paper_palm_velocity = env.palm_velocity
    trace = enable_wrist_trace(env)
    model = env.physics.model
    dofs = hand_dofs(env)
    wrist_dofs = [int(env.reference.model.joint(name).dofadr[0]) for name in WRIST_JOINTS]
    originals = {
        "armature": wp.to_torch(model.dof_armature).clone(),
        "damping": wp.to_torch(model.dof_damping).clone(),
        "inverse": wp.to_torch(model.dof_invweight0).clone(),
        "eq_data": wp.to_torch(model.eq_data).clone(),
        "actuator_gainprm": wp.to_torch(model.actuator_gainprm).clone(),
        "actuator_biasprm": wp.to_torch(model.actuator_biasprm).clone(),
    }
    hand = torch.zeros(env.reference.model.ngeom, dtype=torch.bool, device=env.device)
    bodies = set(env.reference.index.contact_bodies)
    for geom in range(env.reference.model.ngeom):
        if int(env.reference.model.geom_bodyid[geom]) in bodies:
            hand[geom] = True
    object_geom = int(env.reference.model.geom("object_geom").id)
    cases = {
        "current": {"armature": 0.0, "wrist_damping": None},
        "armature_2e-4": {"armature": 2e-4, "wrist_damping": None},
        "wrist_damping_0p5": {"armature": 0.0, "wrist_damping": 0.5},
        "armature_and_wrist_damping": {"armature": 2e-4, "wrist_damping": 0.5},
    }
    results = {}
    for name, setting in cases.items():
        print(f"[branch] {name}", flush=True)
        results[name] = run_branch(
            env,
            setting,
            originals,
            dofs,
            wrist_dofs,
            args.phase_steps or None,
            hand,
            object_geom,
        )
        (args.output / "partial.json").write_text(json.dumps(results, indent=2) + "\n")
    cpu = None if args.skip_cpu else cpu_short_step(bank)
    report = {
        "kind": "from-reset wrist armature and damping comparison",
        "defaults_changed": False,
        "qvel_clipped": False,
        "position_gains_changed": False,
        "limit_timeconst_s": 0.002,
        "hardware_speed_description_rad_s": SPEED_LIMIT,
        "near_limit_margin_rad": MARGIN,
        "contact_torque_floor_nm": TORQUE_FLOOR,
        "objects": OBJECTS,
        "scales": [0.8, 1.0, 1.2],
        "worlds": args.worlds,
        "evaluation": True,
        "randomized": False,
        "phases": [
            {
                "name": name,
                "policy_steps": args.phase_steps or count,
                "pose": pose,
                "score": score,
                "palm": mode,
            }
            for name, count, pose, score, mode in PHASES
        ],
        "closure_target_rad": CLOSE,
        "mimic_pairs": list(MIMIC_JOINTS),
        "trace_names": trace.names,
        "script_sha256": sha256(Path(__file__)),
        "results": results,
        "cpu_warp_short_step": cpu,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"wrote": str(args.output / "report.json"), "cpu": cpu}, indent=2), flush=True)


if __name__ == "__main__":
    main()
