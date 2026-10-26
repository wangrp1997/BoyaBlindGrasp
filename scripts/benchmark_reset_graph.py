"""Compare strict eager/captured resets from identical states and RNG.

This is a reset latency/acceptance diagnostic, not a learning improvement claim.
The full object bank is retained unless --objects is explicitly provided.
"""

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/failure_reset_candidate.toml"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--objects", nargs="*")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--kinds", nargs="+", choices=("full", "partial"),
                        default=["full", "partial"])
    parser.add_argument("--report-only", action="store_true",
                        help="Report trajectory differences without asserting identity; "
                             "acceptance and isolation checks remain mandatory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds < 2 or args.repeats < 1:
        parser.error("At least two worlds and one repeat are required")
    args.output.mkdir(parents=True, exist_ok=False)
    captured_sources = [Path(__file__), args.config,
                        *Path("src/boya_blind_grasp").glob("*.py")]
    for path in captured_sources:
        relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
        destination = args.output / "source_at_run" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    torch.set_num_threads(2)  # Match the production training entry point.
    bank = ObjectBank(args.data_root, load_config(args.config), object_ids=args.objects)
    env = WarpTask(bank, worlds=args.worlds, evaluation=not args.randomize,
                   capture_physics=False, capture_reset=False)
    variants = torch.arange(args.worlds, device=env.device) % len(bank.variants)
    if args.worlds >= len(bank.variants):
        assert variants.unique().numel() == len(bank.variants)
    report = {"scope": __doc__, "worlds": args.worlds, "variants": len(bank.variants),
              "randomize": args.randomize, "torch_cpu_threads": torch.get_num_threads(),
              "configuration_sha256": sha256(args.config),
              "fingerprint": bank.fingerprint, "sources_sha256": {
                  str(path): sha256(path) for path in captured_sources}, "results": []}
    fields = ("qpos", "qvel", "ctrl", "history_q", "history_error", "phase", "engaged",
              "elapsed", "palm_command", "finger_command", "settling_steps", "reset_ready")
    masks = {"full": torch.ones(env.worlds, device=env.device, dtype=torch.bool),
             "partial": torch.arange(env.worlds, device=env.device) % 3 == 0}
    # Full snapshots include solver/contact caches, model values, RNG and task
    # arrays. Restoration is outside each timed reset. The graph's private
    # acceptance buffers are freshly initialized by every reset call.
    masks = {name: masks[name] for name in args.kinds}
    for kind, mask in masks.items():
        saved = TaskSnapshot.capture(env)
        untouched = {name: getattr(env, name)[~mask].clone() for name in fields}
        for repeat in range(args.repeats):
            outputs = {}
            for mode in (["eager", "graph"] if repeat % 2 == 0 else ["graph", "eager"]):
                saved.restore(env)
                env.capture_reset = mode == "graph"
                torch.cuda.synchronize(env.device)
                started = time.monotonic()
                env.reset(mask, variant=variants, randomize=args.randomize)
                torch.cuda.synchronize(env.device)
                seconds = time.monotonic() - started
                assert env.reset_ready.all()
                output = {name: getattr(env, name).clone() for name in fields}
                for name, before in untouched.items():
                    torch.testing.assert_close(output[name][~mask], before, atol=0, rtol=0)
                outputs[mode] = output
                np.savez_compressed(
                    args.output / f"{kind}_{repeat}_{mode}.npz",
                    **{name: value.cpu().numpy() for name, value in output.items()})
                row = {"kind": kind, "repeat": repeat, "implementation": mode,
                       "worlds_reset": int(mask.sum()), "wall_seconds": seconds,
                       "accepted": int(env.reset_ready.sum()),
                       "selected_min_steps": int(env.settling_steps[mask].min()),
                       "selected_max_steps": int(env.settling_steps[mask].max()),
                       "other_worlds_preserved_exactly": True,
                       "profile": env.last_reset_profile}
                report["results"].append(row)
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(row), flush=True)
            eager, graph = outputs["eager"], outputs["graph"]
            differences = {}
            for name in fields:
                left, right = eager[name], graph[name]
                differences[name] = (float((left - right).abs().max())
                                     if left.dtype != torch.bool else int((left != right).sum()))
            report.setdefault("comparisons", []).append({
                "kind": kind, "repeat": repeat, "max_absolute_differences": differences})
            report["comparisons"][-1]["strict_identity_passed"] = (
                differences["settling_steps"] == 0
                and all(differences[name] <= 2e-5 for name in
                        ("qpos", "qvel", "ctrl", "history_q", "history_error")))
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            if not args.report_only:
                torch.testing.assert_close(eager["settling_steps"], graph["settling_steps"],
                                           atol=0, rtol=0)
                for name in ("qpos", "qvel", "ctrl", "history_q", "history_error"):
                    torch.testing.assert_close(eager[name], graph[name], atol=2e-5, rtol=0)
    for kind in masks:
        warm = [row for row in report["results"] if row["kind"] == kind
                and row["profile"]["capture_wall_seconds"] == 0]
        timings = {mode: statistics.median(row["wall_seconds"] for row in warm
                                         if row["implementation"] == mode)
                   for mode in ["eager", "graph"]
                   if any(row["implementation"] == mode for row in warm)}
        if len(timings) == 2:
            timings["warm_speedup"] = timings["eager"] / timings["graph"]
        report.setdefault("timing_summary", {})[kind] = timings
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["timing_summary"]), flush=True)


if __name__ == "__main__":
    main()
