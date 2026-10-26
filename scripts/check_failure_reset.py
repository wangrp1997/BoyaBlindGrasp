"""Validate optional assistance as terminal failure + ordinary reset.

The Warp branch deliberately constructs lost-object test fixtures. They are
validation setup, not training trajectories or production-time rescue writes.
All object variants remain in the distribution and use the original settling
acceptance when starting a fresh episode.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.episode_failure import FailureRegion
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "warp"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/failure_reset_candidate.toml"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve()) if args.prior else ""
    bank = ObjectBank(args.data_root, config)
    region = FailureRegion.from_bank(bank)
    write(args.output / "configuration.json", config)
    write(args.output / "assets.json", bank.metadata)
    for rel in ("scripts/check_failure_reset.py", "src/boya_blind_grasp/episode_failure.py",
                "src/boya_blind_grasp/episode_failure_device.py", "src/boya_blind_grasp/task.py",
                "src/boya_blind_grasp/warp_task.py", "src/boya_blind_grasp/learning.py"):
        path = args.output / "source_at_run" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository_root() / rel, path)
    report = {"scope": __doc__, "backend": args.backend, "variants": len(bank.variants),
              "contact_reach_outer_bound_m": region.contact_reach,
              "object_radius_max_m": float(region.object_radii.max()),
              "configuration_sha256": sha256(args.config), "script_sha256": sha256(__file__),
              "learned_policy": False, "results": []}
    if args.backend == "cpu":
        env = PaperTaskEnv(bank, evaluation=True)
        for i, variant in enumerate(bank.variants):
            env.reset(variant=i, randomize=False)
            assert env.reset_ready and not env.update_failure_end()
            row = {"object_id": variant.object_id, "scale": variant.scale,
                   "settling_seconds": env.settling_steps * env.task["physics_dt"],
                   "false_failure": False}
            report["results"].append(row)
            report["wall_seconds"] = time.monotonic() - started
            write(args.output / "report.json", report)
            print(json.dumps(row), flush=True)
    else:
        import torch

        from boya_blind_grasp.warp_task import WarpTask

        env = WarpTask(bank, worlds=args.worlds, evaluation=True)
        groups = torch.arange(args.worlds, device=env.device) % 3
        variants = (torch.arange(args.worlds, device=env.device) // 3) % len(bank.variants)
        env.reset(variant=variants, randomize=False)
        assert not env.update_failure_end().any()
        ground, remote, normal = groups == 0, groups == 1, groups == 2
        if args.worlds >= 3 * len(bank.variants):
            assert all(torch.unique(variants[mask]).numel() == len(bank.variants)
                       for mask in (ground, remote, normal))
        obj, dof = env.index.object_qpos, env.index.object_dof
        table = env.reference.model.geom("table").id
        floor_y = (env.reference.model.geom_pos[table, 1]
                   + env.reference.model.geom_size[table, 1]
                   + float(region.object_radii.max()) + .10)
        # Controlled test fixtures: one cohort on the floor outside the table,
        # one beyond the conservative robot reach, one remains at accepted reset.
        env.qpos[ground, obj + 1] = floor_y
        env.qpos[ground, obj + 2] -= region.table_top
        env.qpos[remote, obj] = 4.
        env.qpos[remote, obj + 2] = 1.5
        env.qvel[~normal, dof:dof + 6] = 0.
        env.physics.mw.forward(env.physics.model, env.physics.data)
        first_reason = torch.zeros(args.worlds, dtype=torch.long, device=env.device)
        action = torch.zeros((args.worlds, 17), device=env.device)
        action[:, :16] = env.open_pose
        for step in range(6):
            _, _, terminated, truncated, info = env.step(action)
            assert not (terminated & normal).any(), "Healthy cohort falsely terminated"
            assert not truncated.any()
            first_reason.copy_(torch.where(
                (first_reason == 0) & terminated, info["failure_reason"], first_reason))
            preserved = {name: getattr(env, name)[~terminated].clone() for name in (
                "qpos", "qvel", "ctrl", "phase", "elapsed", "palm_command", "finger_command",
                "history_q", "history_error", "failure_reason", "failure_pending",
                "failure_elapsed", "failure_floor_contact")}
            if terminated.any():
                env.reset(terminated, variant=variants, randomize=False)
                for name, value in preserved.items():
                    torch.testing.assert_close(
                        getattr(env, name)[~terminated], value, atol=0, rtol=0)
                assert not env.failure_reason[terminated].any()
                assert (env.elapsed[terminated] == 0).all()
            row = {"policy_step": step + 1, "new_failures": int(terminated.sum()),
                   "fallen": int((first_reason == 1).sum()),
                   "unreachable": int((first_reason == 2).sum()),
                   "healthy_cohort_failures": int(((first_reason != 0) & normal).sum()),
                   "unselected_worlds_preserved_exactly": True}
            report["results"].append(row)
            print(json.dumps(row), flush=True)
            if (first_reason[~normal] != 0).all():
                break
        assert (first_reason[ground] == 1).all()
        assert (first_reason[remote] == 2).all()
        env.step(action)
        report.update(worlds=args.worlds, accepted_initial_worlds=args.worlds,
                      fallen_worlds=int(ground.sum()), unreachable_worlds=int(remote.sum()),
                      healthy_worlds=int(normal.sum()), all_variants_retained=True,
                      continued_after_resets=True, wall_seconds=time.monotonic() - started)
        write(args.output / "report.json", report)


if __name__ == "__main__":
    main()
