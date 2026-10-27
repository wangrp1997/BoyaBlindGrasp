"""Paired arm-approach diagnostic with open fingers and low score.

Copies the same complete task/physics state and RNG into both branches. Only
object-estimate tracking and the engagement distance differ. A controlled banana
velocity impulse is diagnostic; no learned-grasp or original-environment claim.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.diagnostics import TaskSnapshot, task_arrays
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("configs/score_high_075_candidate.toml"))
    parser.add_argument(
        "--candidate", type=Path, default=Path("configs/near_tracked_reach_candidate.toml")
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument(
        "--objects",
        nargs="+",
        default=["011_banana", "004_sugar_box", "013_apple", "025_mug", "072-b_toy_airplane"],
    )
    parser.add_argument("--seconds", type=float, default=6.048)
    parser.add_argument("--push-at", type=float, default=1.68)
    parser.add_argument("--push-velocity", type=float, default=0.9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= args.push_at or args.push_at < 0:
        parser.error("Need a positive duration after the diagnostic impulse")
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    ids = args.objects
    base = load_config(args.base)
    base["prior"]["path"] = str(args.prior.resolve())
    candidate = load_config(args.candidate)
    candidate["prior"]["path"] = base["prior"]["path"]
    banks = {
        name: ObjectBank(args.data_root, config, object_ids=ids)
        for name, config in [("base", base), ("candidate", candidate)]
    }
    envs = {
        name: WarpTask(bank, worlds=len(bank.variants), evaluation=True)
        for name, bank in banks.items()
    }
    variants = torch.arange(envs["base"].worlds, device=envs["base"].device)
    for env in envs.values():
        env.reset(variant=variants, randomize=False)
    source = envs["base"]
    dest = envs["candidate"]
    for name, value in task_arrays(source).items():
        target = task_arrays(dest).get(name)
        if target is not None and target.shape == value.shape:
            target.copy_(value)
    dest.generator.set_state(source.generator.get_state())
    dest.reach_offset_world.copy_(source.object_estimate - source.reach_position)
    assert torch.equal(source.qpos, dest.qpos) and torch.equal(source.qvel, dest.qvel)
    saved = {name: TaskSnapshot.capture(env) for name, env in envs.items()}
    report = {
        "scope": __doc__,
        "worlds": source.worlds,
        "same_initial_qpos_and_qvel": True,
        "results": [],
    }
    for kind in ("nominal", "banana_push"):
        for name, env in envs.items():
            saved[name].restore(env)
            action = torch.zeros((env.worlds, 17), device=env.device)
            action[:, :16] = env.open_pose
            frames = []
            failure = None
            for step in range(round(args.seconds / env.policy_dt)):
                if kind == "banana_push" and step == round(args.push_at / env.policy_dt):
                    mask = torch.tensor(
                        [v.object_id == "011_banana" for v in env.bank.variants], device=env.device
                    )
                    env.qvel[mask, env.index.object_dof] += args.push_velocity
                try:
                    observation, reward, terminated, truncated, info = env.step(action)
                except Exception as error:
                    failure = repr(error)
                    break
                frames.append(
                    {
                        "qpos": env.qpos.cpu().numpy().copy(),
                        "qvel": env.qvel.cpu().numpy().copy(),
                        "palm": env.site_position.cpu().numpy().copy(),
                        "object": env.object_position.cpu().numpy().copy(),
                        "target": env.reach_position.cpu().numpy().copy(),
                        "estimate": env.object_estimate.cpu().numpy().copy(),
                        "engaged": env.engaged.cpu().numpy().copy(),
                        "wrist_overrun": env.wrist_violation.cpu().numpy().copy(),
                    }
                )
                if bool((terminated | truncated).any()):
                    failure = "terminal episode observed"
                    break
            arrays = {key: np.array([r[key] for r in frames]) for key in frames[0]}
            np.savez_compressed(out / f"{kind}_{name}.npz", **arrays)
            row = {
                "kind": kind,
                "branch": name,
                "steps": len(frames),
                "failure": failure,
                "variants": [],
            }
            for j, v in enumerate(env.bank.variants):
                e = np.flatnonzero(arrays["engaged"][:, j])
                k = int(e[0]) if len(e) else None
                row["variants"].append(
                    {
                        "object_id": v.object_id,
                        "scale": v.scale,
                        "first_engage_seconds": (k + 1) * env.policy_dt if k is not None else None,
                        "first_engage_palm_distance_m": float(
                            np.linalg.norm(arrays["palm"][k, j] - arrays["object"][k, j])
                        )
                        if k is not None
                        else None,
                        "final_target_error_m": float(
                            np.linalg.norm(arrays["palm"][-1, j] - arrays["target"][-1, j])
                        ),
                        "final_current_object_target_error_m": float(
                            np.linalg.norm(
                                arrays["palm"][-1, j]
                                - (
                                    arrays["object"][-1, j]
                                    - dest.reach_offset_world[j].cpu().numpy()
                                )
                            )
                        ),
                        "final_object": arrays["object"][-1, j].tolist(),
                    }
                )
            row["wrist_overrun_max_deg"] = float(np.rad2deg(arrays["wrist_overrun"]).max())
            report["results"].append(row)
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "kind": kind,
                        "branch": name,
                        "steps": len(frames),
                        "failure": failure,
                        "bananas": [v for v in row["variants"] if v["object_id"] == "011_banana"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
