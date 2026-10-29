"""Validate every support candidate under production reset settings, offline.

Training still samples poses online. This tool admits their finite support set:
three randomized resets per candidate plus an uninterrupted natural rest window.
A failed candidate is omitted; its object/scale and verified reference are retained.
"""

import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path

import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.prepared_reset import INTEGRATION_FIELDS
from boya_blind_grasp.reset_graph import ResetGraph
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.settling import ResetNotSettledError, Settling
from boya_blind_grasp.support_poses import POSE_POOL_MODE
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Retain the exact existing verified pose as index zero")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261029)
    args = parser.parse_args()
    if args.repetitions < 3:
        parser.error("At least three independent randomized checks per candidate required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()
    source = json.loads(args.candidate.read_text())
    reference_rows = json.loads(args.reference.read_text())["entries"]
    references = {(r["object_id"], float(r["scale"])): r for r in reference_rows}
    entries = []
    pairs = []
    for i, row in enumerate(source["entries"]):
        entry = {key: row[key] for key in (
            "object_id", "scale", "source_mesh_sha256", "source_frame_center")}
        entry["poses"] = [{"pose_wxyz": pose["pose_wxyz"], "source_trial": pose["trial"]}
                          for pose in row["poses"]]
        assert row["poses"][0]["proposal"] == "baseline"
        original = references[entry["object_id"], float(entry["scale"])]
        entry["poses"][0] = {"pose_wxyz": original["pose_wxyz"], "source_trial": 0,
                             "source": "original_verified_support_pose"}
        entries.append(entry)
        pairs.extend((i, j) for j in range(len(entry["poses"])))
    pool = {
        "mode": POSE_POOL_MODE, "object_frame": "mesh_com_v1",
        "collision_proxy_manifest_sha256": source["collision_proxy_manifest_sha256"],
        "production_compatible": False, "entries": entries,
        "candidate_source_sha256": sha256(args.candidate),
        "original_reference_catalog_sha256": sha256(args.reference),
        "orientation_interpretation": (
            "Sampled support directions; spherical/curved geometry may have equivalent or "
            "continuous orientations. Counts are not a count of flat support faces."),
    }
    temporary_catalog = args.output / "candidate_input.json"
    write_json(temporary_catalog, pool)
    config = load_config(args.config)
    config["task"].update(spawn_orientation=POSE_POOL_MODE,
                          support_pose_catalog=str(temporary_catalog.resolve()),
                          support_pose_max_attempts=4, support_pose_sampling="uniform_modes_v1")
    config["prior"]["path"] = str(args.prior.resolve())
    bank = ObjectBank(args.data_root, config)
    assert len(bank.variants) == len(entries) == 237
    assert all((v.object_id, v.scale) == (r["object_id"], r["scale"])
               for v, r in zip(bank.variants, entries))
    env = WarpTask(bank, worlds=len(pairs), seed=args.seed, capture_physics=False,
                   capture_reset=True, compact_reset=False, prepared_reset_worlds=0)
    variants = env.tensor([v for v, _ in pairs], dtype=torch.long)
    poses = env.tensor([p for _, p in pairs], dtype=torch.long)
    accepted = torch.ones(env.worlds, dtype=torch.bool, device=env.device)
    table = env.reference.model.geom("table").id
    table_top = (env.reference.model.geom_pos[table, 2]
                 + env.reference.model.geom_size[table, 2])
    settings = Settling.from_task(env.task)
    rest_settings = dataclasses.replace(settings, minimum=settings.hold,
                                        maximum=settings.hold)
    natural_graph = None
    trials = []
    write_json(args.output / "configuration.json", config)
    write_json(args.output / "assets.json", bank.metadata)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    for repeat in range(args.repetitions):
        began = time.monotonic()
        try:
            env.reset(randomize=True, variant=variants, support_pose=poses)
        except ResetNotSettledError:
            pass
        # Explicit pose probes never retry. Read accepted snapshots even if a
        # different world failed; no failed initial state is declared accepted.
        reset_pass = ~env._reset_graph.remaining.clone()
        reset_profile = dict(env.last_reset_profile or {})
        state = {name: value.clone() for name, value in env._reset_graph.accepted.items()}
        for name in INTEGRATION_FIELDS:
            wp.to_torch(getattr(env.physics.data, name)).copy_(state[name])
        env.physics.mw.forward(env.physics.model, env.physics.data)
        env.reset_ready.zero_()
        if natural_graph is None:
            natural_graph = ResetGraph(env, rest_settings, table, table_top, state)
        try:
            natural_graph.run(reset_pass, state)
        except ResetNotSettledError:
            pass
        rest_pass = reset_pass & ~natural_graph.remaining
        accepted &= rest_pass
        rows = [{
            "object_id": bank.variants[variant].object_id,
            "scale": bank.variants[variant].scale, "pose_index": pose,
            "reset_pass": bool(reset_pass[i]), "natural_rest_pass": bool(rest_pass[i]),
            "mass_multiplier": float(env.mass_multiplier[i]),
            "gain_multiplier": float(env.gain_multiplier[i]),
            "speed_multiplier": float(env.speed_multiplier[i]),
        } for i, (variant, pose) in enumerate(pairs)]
        trial_file = args.output / f"trial_{repeat:02d}.json"
        write_json(trial_file, rows)
        torch.save({"qpos": env.qpos.cpu(), "qvel": env.qvel.cpu(),
                    "reset_pass": reset_pass.cpu(), "rest_pass": rest_pass.cpu(),
                    "variants": variants.cpu(), "pose_indices": poses.cpu()},
                   args.output / f"trial_{repeat:02d}.pt")
        summary = {"repeat": repeat, "worlds": env.worlds,
                   "reset_pass": int(reset_pass.sum()), "natural_rest_pass": int(rest_pass.sum()),
                   "all_trials_pass_so_far": int(accepted.sum()),
                   "reset_profile": reset_profile, "trial_file_sha256": sha256(trial_file),
                   "wall_seconds": time.monotonic() - began}
        trials.append(summary)
        write_json(args.output / "progress.json", {"trials": trials})
        print(json.dumps(summary), flush=True)
    accepted_cpu = accepted.cpu().tolist()
    masks = {(variant, pose): good for (variant, pose), good in zip(pairs, accepted_cpu)}
    missing_reference = []
    for i, entry in enumerate(entries):
        if not masks[i, 0]:
            missing_reference.append([entry["object_id"], entry["scale"]])
        entry["poses"] = [pose for j, pose in enumerate(entry["poses"]) if masks[i, j]]
    report = {
        "mode": "randomized_reset_and_natural_rest_v1", "seed": args.seed,
        "worlds": env.worlds, "objects": 79, "variants": 237,
        "repetitions": args.repetitions, "trials": trials,
        "strict_settings": dataclasses.asdict(settings),
        "additional_natural_rest_seconds": settings.hold,
        "accepted_candidates": int(accepted.sum()),
        "rejected_candidates": int((~accepted).sum()),
        "missing_verified_reference": missing_reference,
        "variants_without_any_pose": sum(not e["poses"] for e in entries),
        "pose_counts": [{"object_id": e["object_id"], "scale": e["scale"],
                         "count": len(e["poses"])} for e in entries],
        "source_candidate_sha256": sha256(args.candidate),
        "generator_sha256": sha256(__file__),
        "repository_root": str(repository_root()),
        "wall_seconds": time.monotonic() - started,
    }
    report_path = args.output / "validation_report.json"
    write_json(report_path, report)
    if missing_reference or report["variants_without_any_pose"]:
        raise RuntimeError(f"Reference/coverage validation failed: {missing_reference}")
    pool.update(production_compatible=True, validation_report_sha256=sha256(report_path),
                validation_mode=report["mode"], validation_repetitions=args.repetitions,
                additional_natural_rest_seconds=settings.hold)
    args.catalog_output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.catalog_output, pool)
    print(json.dumps({"complete": True, "accepted_candidates": report["accepted_candidates"],
                      "rejected_candidates": report["rejected_candidates"],
                      "catalog": str(args.catalog_output), "catalog_sha256": sha256(
                          args.catalog_output)}), flush=True)


if __name__ == "__main__":
    main()
