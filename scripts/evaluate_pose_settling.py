"""Apply the current fixed-anchor pose window to saved, uninterrupted trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.settling import Settling, within_pose_window
from boya_blind_grasp.task import load_config


def evaluate(motion, dt, settings, bounds=None):
    worlds = motion.shape[1]
    reference = np.array(motion[0, :, :7], copy=True)
    consecutive = np.zeros(worlds, dtype=int)
    speed_consecutive = np.zeros(worlds, dtype=int)
    speed_accepted = np.zeros(worlds, dtype=bool)
    accepted = np.full(worlds, -1, dtype=int)
    required = int(np.ceil(settings.hold / dt))
    minimum = round(settings.minimum / dt)
    for step in range(1, len(motion)):
        pose = np.asarray(motion[step, :, :7])
        good = within_pose_window(pose, reference, settings)
        if bounds is not None:
            center, halfwidth, top = bounds
            good &= (pose[:, 2] >= top) & (np.abs(pose[:, :2] - center) <= halfwidth).all(-1)
        velocity = np.asarray(motion[step, :, 7:])
        speed_quiet = (np.linalg.norm(velocity[:, :3], axis=-1) <= 0.002) & (
            np.linalg.norm(velocity[:, 3:], axis=-1) <= 0.02
        )
        if bounds is not None:
            speed_quiet &= (pose[:, 2] >= top) & (np.abs(pose[:, :2] - center) <= halfwidth).all(-1)
        speed_consecutive = np.where(speed_quiet, speed_consecutive + 1, 0)
        speed_accepted |= speed_consecutive >= int(np.ceil(0.2 / dt))
        reference[~good] = pose[~good]
        consecutive = np.where(good, consecutive + 1, 0)
        newly = (accepted < 0) & (consecutive >= required) & (step >= minimum)
        accepted[newly] = step
    rows = []
    for world, step in enumerate(accepted):
        row = dict(
            world=world,
            accepted=bool(step >= 0),
            acceptance_s=float(step * dt) if step >= 0 else None,
        )
        if step >= 0:
            end = min(len(motion), step + round(1 / dt) + 1)
            future = np.asarray(motion[step:end, world, :7])
            p = future[:, :3] - future[0, :3]
            q = future[:, 3:7] / np.linalg.norm(future[:, 3:7], axis=-1, keepdims=True)
            sign = np.where((q * q[0]).sum(-1, keepdims=True) >= 0, 1, -1)
            angle = 4 * np.arcsin(np.clip(np.linalg.norm(q * sign - q[0], axis=-1) / 2, 0, 1))
            row.update(
                future_observed_s=(len(future) - 1) * dt,
                post_accept_position_excursion_mm=float(np.linalg.norm(p, axis=-1).max() * 1000),
                post_accept_rotation_excursion_deg=float(np.rad2deg(angle).max()),
            )
        rows.append(row)
    return dict(
        worlds=worlds,
        accepted=int((accepted >= 0).sum()),
        failed=int((accepted < 0).sum()),
        historical_speed_condition_accepted=int(speed_accepted.sum()),
        per_world=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "script_at_run.py").write_bytes(Path(__file__).read_bytes())
    task = load_config()["task"]
    settings = Settling.from_task(task)
    report = dict(settings=settings.__dict__, script_sha256=sha256(__file__), results=[])
    for run in args.runs:
        source = json.loads((run / "report.json").read_text())
        path = run / "object_motion_1ms.npy"
        motion = np.load(path, mmap_mode="r")
        result = evaluate(
            motion,
            source["physics_dt"],
            settings,
            (np.array([-0.1, 0.15]), np.array([0.7, 0.7]), 0.6),
        )
        result.update(
            run=str(run),
            source_report_sha256=sha256(run / "report.json"),
            source_trajectory_sha256=sha256(path),
            source_recorded_acceptance_mode=source.get("reset_acceptance_mode", "stationary_v1"),
            source_reported_gate_failed=source["strict_gate_failed"],
        )
        choices = source.get("per_world", [])
        for row, old in zip(result["per_world"], choices, strict=True):
            row.update(object_id=old["object_id"], scale=old["scale"])
        report["results"].append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "per_world"}), flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
