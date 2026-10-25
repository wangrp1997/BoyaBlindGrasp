"""Replay selected reset initial states in the complete CPU robot/object scene."""

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np
from analyze_reset_support import pose_excursion

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import RobotIndex
from boya_blind_grasp.task import BODY_FIELDS, GEOM_FIELDS, ObjectBank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--worlds", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.run / "configuration.json").read_text())
    bank = ObjectBank(args.data_root, config)
    index = RobotIndex(bank.model)
    initial = np.load(args.run / "initial_world_state.npz")
    choices = np.load(args.run / "variant_index.npy")
    original = np.load(args.run / "object_motion_1ms.npy", mmap_mode="r")
    dt = config["task"]["physics_dt"]
    start = len(original) - round(1 / dt) - 1
    results = []
    for world in args.worlds:
        variant = bank.variants[int(choices[world])]
        model = copy.copy(bank.model)
        for field in BODY_FIELDS:
            value = variant.body[field]
            if field in ("body_mass", "body_inertia", "body_subtreemass"):
                value = value * initial["mass_multiplier"][world]
            getattr(model, field)[index.object_body] = value
        for geom in bank.object_geoms:
            model.geom_dataid[geom] = variant.mesh_id
            for field in GEOM_FIELDS:
                getattr(model, field)[geom] = variant.geom[field]
        for field in ("actuator_gainprm", "actuator_biasprm"):
            getattr(model, field)[index.finger_act] *= initial["gain_multiplier"][world]
        data = mujoco.MjData(model)
        mujoco.mj_setConst(model, data)
        for field in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            getattr(data, field)[:] = initial[field][world]
        states = np.empty((len(original), 13))
        states[0] = np.r_[data.qpos[index.object_qpos:index.object_qpos + 7],
                          data.qvel[index.object_dof:index.object_dof + 6]]
        constraint = np.empty((len(original) - 1, 6))
        for step in range(len(original) - 1):
            mujoco.mj_step(model, data)
            states[step + 1] = np.r_[data.qpos[index.object_qpos:index.object_qpos + 7],
                                     data.qvel[index.object_dof:index.object_dof + 6]]
            constraint[step] = data.qfrc_constraint[index.object_dof:index.object_dof + 6]
        np.savez_compressed(args.output / f"world_{world}.npz", cpu=states,
                            cpu_constraint=constraint, warp=np.asarray(original[:, world]))
        delta_mm = np.linalg.norm(states[:, :3] - original[:, world, :3], axis=-1) * 1000
        first_difference = {}
        for threshold in (0.001, 0.01, 0.1, 1.0, 5.0):
            frames = np.flatnonzero(delta_mm > threshold)
            first_difference[str(threshold)] = float(frames[0] * dt) if len(frames) else None
        row = {
            "world": world, "object_id": variant.object_id, "scale": variant.scale,
            "initial_object_state_max_abs_error": float(np.abs(states[0]
                                                               - original[0, world]).max()),
            "cpu_last_second": pose_excursion(states[start:]),
            "warp_last_second": pose_excursion(np.asarray(original[start:, world])),
            "first_position_difference_above_mm_seconds": first_difference,
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "scope": __doc__, "mujoco_version": mujoco.__version__, "source_run": str(args.run),
        "source_report_sha256": sha256(args.run / "report.json"),
        "script_sha256": sha256(__file__), "results": results,
        "limitations": ("Independent CPU dynamics from reset; "
                        "cross-backend trajectories need not match"),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
