"""Prepare stable poses by actual dynamics of the new collision geometry.

Preparation can wait longer than a training reset. It never freezes an object,
clears velocity, changes the training acceptance window, or removes a source.
"""

import argparse
import concurrent.futures
import copy
import json
import os
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def prepare(job):
    object_id, config, data_root, seconds, output, attempts = job
    original = copy.deepcopy(config)
    config["task"].update(settle_mode="fixed", settle_seconds=0.0)
    bank = ObjectBank(data_root, config, object_ids=[object_id])
    env = PaperTaskEnv(bank, evaluation=True)
    dt = config["task"]["physics_dt"]
    task = original["task"]
    hold = round(task["settle_pose_window_seconds"] / dt)
    rows = []
    for index, variant in enumerate(bank.variants):
        address = env.index.object_qpos
        rng = np.random.default_rng(0)
        for attempt in range(attempts):
            env.reset(variant=index, randomize=False)
            if attempt:
                # Offline preparation only: begin another genuine drop, then integrate
                # without changing velocity or pose until the original window passes.
                quaternion = rng.normal(size=4)
                quaternion /= np.linalg.norm(quaternion)
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, quaternion)
                vertices = bank.proxies.support_vertices[index]
                bottom = (vertices @ rotation.reshape(3, 3).T)[:, 2].min()
                table_top = env.model.geom("table").pos[2] + env.model.geom("table").size[2]
                env.data.qpos[address + 2] = table_top - bottom
                env.data.qpos[address + 3 : address + 7] = quaternion
                mujoco.mj_forward(env.model, env.data)
            anchor = env.data.qpos[address : address + 7].copy()
            consecutive = 0
            trajectory = []
            accepted = False
            for step in range(round(seconds / dt)):
                mujoco.mj_step(env.model, env.data)
                pose = env.data.qpos[address : address + 7].copy()
                distance = np.linalg.norm(pose[:3] - anchor[:3])
                dot = np.clip(abs(pose[3:] @ anchor[3:]), 0, 1)
                angle = 2 * np.arccos(dot)
                if (
                    distance <= task["settle_position_tolerance"]
                    and angle <= task["settle_rotation_tolerance"]
                ):
                    consecutive += 1
                else:
                    consecutive = 0
                    anchor = pose.copy()
                trajectory.append(pose)
                if consecutive >= hold:
                    accepted = True
                    break
            if accepted:
                break
        row = {
            "object_id": object_id,
            "scale": variant.scale,
            "passed": accepted,
            "wait_s": (step + 1) * dt,
            "orientation_attempt": attempt,
            "source_mesh_sha256": variant.source_sha256,
            "source_frame_center": variant.source_center.tolist(),
            "pose_wxyz": pose.tolist(),
            "final_velocity": env.data.qvel[-6:].tolist(),
        }
        if accepted:
            tail = np.array(trajectory[-hold:])
            row["source_last_2s_position_excursion_mm"] = float(
                np.linalg.norm(tail[:, :3] - anchor[:3], axis=1).max() * 1000
            )
            row["source_last_2s_rotation_excursion_deg"] = float(
                np.rad2deg(2 * np.arccos(np.clip(abs(tail[:, 3:] @ anchor[3:]), 0, 1))).max()
            )
        rows.append(row)
        print(
            json.dumps(
                {
                    "object": object_id,
                    "scale": variant.scale,
                    "passed": accepted,
                    "wait_s": row["wait_s"],
                }
            ),
            flush=True,
        )
    path = output / f"{object_id}.json"
    path.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--orientation-attempts", type=int, default=1)
    parser.add_argument("--initial-catalog", type=Path,
                        help="Optional initial orientations; final poses still require dynamics")
    args = parser.parse_args()
    if args.workers < 1 or args.seconds < 2 or args.orientation_attempts < 1:
        parser.error("Positive workers and at least two seconds required")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    config = load_config(args.config)
    if args.initial_catalog:
        config["task"]["support_pose_catalog"] = str(args.initial_catalog.resolve())
    source = json.loads((args.data_root / "ycb/manifest.json").read_text())
    objects = config["objects"]["ids"] or sorted(
        e["id"] for e in source["objects"] if e.get("mesh")
    )
    args.output.mkdir(parents=True, exist_ok=False)
    source_dir = args.output / "source_at_run"
    source_dir.mkdir()
    for source_path in (repository_root() / "src/boya_blind_grasp").glob("*.py"):
        shutil.copy2(source_path, source_dir / source_path.name)
    shutil.copy2(__file__, source_dir / Path(__file__).name)
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = sum(
            pool.map(
                prepare,
                [
                    (
                        o,
                        copy.deepcopy(config),
                        args.data_root,
                        args.seconds,
                        args.output,
                        args.orientation_attempts,
                    )
                    for o in objects
                ],
            ),
            [],
        )
    missing = [r for r in rows if not r["passed"]]
    proxy = Path(config["objects"]["collision_proxy_manifest"])
    catalog = {
        "mode": "verified_support_pose_v1",
        "object_frame": "mesh_com_v1",
        "collision_proxy_manifest_sha256": sha256(proxy),
        "preparation_config": config,
        "generator_sha256": sha256(__file__),
        "wall_seconds": time.monotonic() - started,
        "entries": [r for r in rows if r["passed"]],
        "missing": missing,
        "limitations": [
            "Nominal CPU preparation, not randomized GPU acceptance.",
            "Final orientation comes from actual dynamics; original source assets unchanged.",
        ],
    }
    (args.output / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": len(rows) - len(missing),
                "failed": len(missing),
                "wall_seconds": catalog["wall_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
