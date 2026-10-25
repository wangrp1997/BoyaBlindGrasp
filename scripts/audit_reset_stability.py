"""Check every full-YCB world starts stationary with compiled collision hulls."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spawn-clearance", type=float)
    parser.add_argument("--roll-pitch-halfwidth", type=float)
    parser.add_argument("--table-sliding-friction", type=float)
    parser.add_argument("--warp-collision-kernel", choices=("legacy", "support_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.table_sliding_friction is not None and (
        not np.isfinite(args.table_sliding_friction) or args.table_sliding_friction < 0
    ):
        parser.error("Table sliding friction must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()
    config = load_config()
    if args.warp_collision_kernel is not None:
        config["simulation"]["warp_collision_kernel"] = args.warp_collision_kernel
    if args.spawn_clearance is not None:
        config["task"]["spawn_clearance"] = args.spawn_clearance
    if args.roll_pitch_halfwidth is not None:
        config["randomization"]["roll_pitch_halfwidth"] = args.roll_pitch_halfwidth
    config["prior"]["path"] = str(args.prior.resolve())
    config["objects"]["ids"] = []
    config["ppo"]["worlds"] = args.worlds
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Building full object bank", flush=True)
    bank = ObjectBank(args.data_root, config)
    table = bank.model.geom("table").id
    if args.table_sliding_friction is not None:
        # Diagnostic override only: the default scene and training model stay
        # unchanged. This is not a paper-supplied or calibrated coefficient.
        bank.model.geom_friction[table, 0] = args.table_sliding_friction
    hulls = [{"object_id": v.object_id, "scale": v.scale,
              "graph_address": int(bank.model.mesh_graphadr[v.mesh_id]),
              "polygons": int(bank.model.mesh_polynum[v.mesh_id])} for v in bank.variants]
    env = None
    report = {"worlds": args.worlds, "seed": args.seed, "hulls": hulls,
              "prior_sha256": sha256(args.prior), "original_paper_environment": False,
              "table_friction_override": args.table_sliding_friction,
              "table_friction": bank.model.geom_friction[table].tolist(),
              "table_condim": int(bank.model.geom_condim[table])}
    try:
        print("Allocating worlds and accepting reset states", flush=True)
        env = WarpTask(bank, worlds=args.worlds, seed=args.seed)
        env.reset()
        env._check_state_and_capacity()
        velocity = env.qvel[:, env.index.object_dof:env.index.object_dof + 6]
        linear = torch.linalg.vector_norm(velocity[:, :3], dim=-1)
        angular = torch.linalg.vector_norm(velocity[:, 3:], dim=-1)
        if not bool((linear <= config["task"]["settle_linear_speed"]).all()):
            raise AssertionError("Accepted object still translates too quickly")
        if not bool((angular <= config["task"]["settle_angular_speed"]).all()):
            raise AssertionError("Accepted object still rotates too quickly")
        if not bool(env.reset_ready.all() & (env.elapsed == 0).all()):
            raise AssertionError("Reset acceptance or episode clock differs")
        counts = torch.bincount(env.variant_index, minlength=len(bank.variants)).cpu().tolist()
        waits = env.settling_steps.cpu().numpy() * config["task"]["physics_dt"]
        report.update(
            passed=True, variants=len(bank.variants),
            represented_variants=sum(n > 0 for n in counts),
            max_linear_speed_m_s=float(linear.max()), max_angular_speed_rad_s=float(angular.max()),
            wait_seconds={"min": float(waits.min()), "median": float(np.median(waits)),
                          "max": float(waits.max())},
            counts=counts,
        )
        np.savez_compressed(
            args.output / "accepted_states.npz", qpos=env.qpos.cpu().numpy(),
            qvel=env.qvel.cpu().numpy(), variant_index=env.variant_index.cpu().numpy(),
            settle_steps=env.settling_steps.cpu().numpy(),
            object_estimate=env.object_estimate.cpu().numpy(),
        )
        if args.worlds > 369:
            v = bank.variants[int(env.variant_index[369])]
            report["world_369"] = {
                "object_id": v.object_id, "scale": v.scale,
                "linear_m_s": float(linear[369]), "angular_rad_s": float(angular[369]),
                "settle_seconds": float(waits[369]),
            }
    except BaseException as error:
        report.update(passed=False, error=str(error))
        if getattr(error, "failures", None) is not None:
            report["unsettled_worlds"] = error.failures
        if env is not None:
            np.savez_compressed(args.output / "unaccepted_states.npz",
                                qpos=env.qpos.cpu().numpy(), qvel=env.qvel.cpu().numpy(),
                                variant_index=env.variant_index.cpu().numpy())
        raise
    finally:
        report["wall_seconds_including_allocation"] = time.monotonic() - started
        report["source_sha256"] = {
            str(path.relative_to(repository_root())): sha256(path)
            for path in [Path(__file__), repository_root() / "configs/reproduction.toml",
                         *sorted((repository_root() / "src/boya_blind_grasp").glob("*.py"))]
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("hulls", "source_sha256", "counts", "unsettled_worlds")}),
              flush=True)


if __name__ == "__main__":
    main()
