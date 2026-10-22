"""From-reset wrist response: contact timeconst and multiccd, three branches.

Diagnostic only. The default robot, joint-limit solref, armature, damping and
position gains stay in place. Branches do not clip measured joint velocity.
MuJoCo 3.16 already enables multiccd, so the third branch turns that flag off
instead of enabling it a second time. Each branch resets before its trajectory.
Output directories must be empty.
"""

import argparse
import json
from pathlib import Path

import mujoco
import torch
import warp as wp
from compare_wrist_inertia_damping import (
    SPEED_LIMIT,
    action_for,
    install_palm,
    summarize_phase,
)
from run_prior_pilot import OBJECTS

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import enable_wrist_trace
from boya_blind_grasp.robot import WRIST_JOINTS
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask

PHASES = (
    ("free_approach", 24, "open", 0.0, "dls"),
    ("finger_contact", 24, "close", 0.0, "dls"),
    ("loaded_return", 24, "close", 0.9, "dls"),
)
MULTICCD = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)


def multiccd_enabled(flags):
    return (int(flags) & MULTICCD) == 0


def apply_branch(env, setting, originals):
    solref = wp.to_torch(env.physics.model.geom_solref)
    solref.copy_(originals["geom_solref"])
    if setting["timeconst"] is not None:
        solref[..., 0] = setting["timeconst"]
    flags = int(originals["disableflags"])
    if setting["multiccd"] is False:
        flags |= MULTICCD
    elif setting["multiccd"] is True:
        flags &= ~MULTICCD
    env.physics.model.opt.disableflags = flags


def branch_check(env, setting, originals):
    model = env.physics.model
    solref = wp.to_torch(model.geom_solref)
    wrist = [int(env.reference.model.joint(name).id) for name in WRIST_JOINTS]
    limit = wp.to_torch(model.jnt_solref)[0, wrist, 0]
    damping = wp.to_torch(model.dof_damping)[0, env.wrist_trace.dofs]
    armature = wp.to_torch(model.dof_armature)[0, env.wrist_trace.dofs]
    gain = wp.to_torch(model.actuator_gainprm)
    return {
        "geom_solref_timeconst_min": float(solref[..., 0].min()),
        "geom_solref_timeconst_max": float(solref[..., 0].max()),
        "geom_solref_dampratio_min": float(solref[..., 1].min()),
        "geom_solref_dampratio_max": float(solref[..., 1].max()),
        "multiccd_enabled": multiccd_enabled(model.opt.disableflags),
        "wrist_limit_timeconst": [float(value) for value in limit],
        "wrist_damping": [float(value) for value in damping],
        "wrist_armature_max": float(armature.max()),
        "actuator_gain_max_abs_change": float((gain - originals["gain"]).abs().max()),
        "requested": setting,
    }


def expect_identity(identity, setting, loaded_multiccd):
    timeconst = 0.008 if setting["timeconst"] is None else setting["timeconst"]
    if abs(identity["geom_solref_timeconst_min"] - timeconst) > 1e-6:
        raise RuntimeError(f"Contact timeconst was not installed: {identity}")
    if abs(identity["geom_solref_timeconst_max"] - timeconst) > 1e-6:
        raise RuntimeError(f"Contact timeconst is not uniform: {identity}")
    if abs(identity["geom_solref_dampratio_min"] - 1.0) > 1e-6:
        raise RuntimeError(f"Contact damping ratio changed: {identity}")
    expected_multiccd = loaded_multiccd if setting["multiccd"] is None else setting["multiccd"]
    if identity["multiccd_enabled"] is not expected_multiccd:
        raise RuntimeError(f"multiccd flag was not installed: {identity}")
    if any(abs(value - 0.002) > 1e-6 for value in identity["wrist_limit_timeconst"]):
        raise RuntimeError(f"Wrist limit solref changed: {identity}")
    if identity["wrist_armature_max"] > 1e-12 or identity["actuator_gain_max_abs_change"] > 1e-6:
        raise RuntimeError(f"Armature or position gain changed: {identity}")


def run_branch(env, setting, originals, steps, hand, object_geom, loaded_multiccd):
    apply_branch(env, setting, originals)
    variants = torch.arange(env.worlds, device=env.device) % len(env.bank.variants)
    env.reset(variant=variants, randomize=False)
    apply_branch(env, setting, originals)
    identity = branch_check(env, setting, originals)
    expect_identity(identity, setting, loaded_multiccd)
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
                "maximum_absolute_velocity_rad_s": (
                    max(row["maximum_absolute_velocity_rad_s"] for row in records)
                    if records
                    else None
                ),
                "samples_above_3p14": sum(row["samples_above_3p14"] for row in records),
                "contact_samples_above_3p14": sum(
                    row["contact_samples_above_3p14"] for row in records
                ),
                "maximum_overrun_deg": (
                    max(row["maximum_overrun_deg"] for row in records) if records else None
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
        print(name, json.dumps(phases[-1], default=str)[:700], flush=True)
        if failure:
            break
    env.palm_velocity = env._paper_palm_velocity
    return {"identity": identity, "failure": failure, "phases": phases}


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
    torch.set_num_threads(2)
    config = load_config()
    config["prior"]["path"] = ""
    bank = ObjectBank(Path("datasets"), config, object_ids=OBJECTS, scales=[0.8, 1.0, 1.2])
    env = WarpTask(bank, worlds=args.worlds, seed=0, evaluation=True, capture_physics=False)
    env._paper_palm_velocity = env.palm_velocity
    enable_wrist_trace(env)
    model = env.physics.model
    loaded_flags = int(model.opt.disableflags)
    loaded_multiccd = multiccd_enabled(loaded_flags)
    if not loaded_multiccd:
        raise RuntimeError("Expected MuJoCo 3.16 to load with multiccd enabled")
    originals = {
        "geom_solref": wp.to_torch(model.geom_solref).clone(),
        "disableflags": loaded_flags,
        "gain": wp.to_torch(model.actuator_gainprm).clone(),
    }
    loaded_timeconst = wp.to_torch(model.geom_solref)[..., 0]
    if float((loaded_timeconst - 0.008).abs().max()) > 1e-6:
        raise RuntimeError("Expected every geom solref timeconst to start at 0.008 s")
    hand = torch.zeros(env.reference.model.ngeom, dtype=torch.bool, device=env.device)
    bodies = set(env.reference.index.contact_bodies)
    for geom in range(env.reference.model.ngeom):
        if int(env.reference.model.geom_bodyid[geom]) in bodies:
            hand[geom] = True
    object_geom = int(env.reference.model.geom("object_geom").id)
    cases = {
        "current_8ms_multiccd": {"timeconst": None, "multiccd": None},
        "solref_4ms_multiccd": {"timeconst": 0.004, "multiccd": None},
        "solref_8ms_multiccd_off": {"timeconst": None, "multiccd": False},
    }
    results = {}
    for name, setting in cases.items():
        print(f"[branch] {name}", flush=True)
        results[name] = run_branch(
            env,
            setting,
            originals,
            args.phase_steps or None,
            hand,
            object_geom,
            loaded_multiccd,
        )
        (args.output / "partial.json").write_text(json.dumps(results, indent=2) + "\n")
    report = {
        "kind": "from-reset wrist contact compliance comparison",
        "defaults_changed": False,
        "qvel_clipped": False,
        "position_gains_changed": False,
        "armature_changed": False,
        "damping_changed": False,
        "loaded_multiccd_enabled": loaded_multiccd,
        "loaded_geom_solref_s": [0.008, 1.0],
        "candidate_timeconst_s": 0.004,
        "candidate_source": "https://github.com/google-deepmind/mujoco/discussions/63",
        "hardware_speed_description_rad_s": SPEED_LIMIT,
        "limit_phases_omitted": "near_limit and return_from_limit already stayed under 0.57 rad/s",
        "contact_distance_scope": "minimum hand-object contact.dist at policy-step ends",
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
        "script_sha256": sha256(Path(__file__)),
        "results": results,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"wrote": str(args.output / "report.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
