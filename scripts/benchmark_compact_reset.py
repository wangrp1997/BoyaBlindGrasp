"""Compare sparse full-batch/compact resets with actual assets and identical RNG."""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/verified_support.toml"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 3, 12])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.counts) < 1 or max(args.counts) > args.worlds // 4 or args.repeats < 1:
        parser.error("Counts must be positive and at most one quarter of worlds")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    sources = [Path(__file__), args.config, *Path("src/boya_blind_grasp").glob("*.py")]
    for path in sources:
        relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
        destination = args.output / "source_at_run" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    report = {"scope": __doc__, "worlds": args.worlds, "randomize": args.randomize,
              "config_sha256": sha256(args.config),
              "sources_sha256": {str(path): sha256(path) for path in sources}, "results": []}
    bank = ObjectBank(args.data_root, load_config(args.config))
    report.update(variants=len(bank.variants), fingerprint=bank.fingerprint)
    env = WarpTask(bank, worlds=args.worlds, capture_reset=True, capture_physics=False)
    variants = torch.arange(args.worlds, device=env.device) % len(bank.variants)
    env.reset(variant=variants, randomize=args.randomize)
    fields = ("qpos", "qvel", "ctrl", "history_q", "history_error", "elapsed", "phase",
              "engaged", "settling_steps", "reset_ready", "palm_command", "finger_command")
    for count in args.counts:
        # Spread selected variants across the complete bank, including large assets.
        selected = torch.linspace(0, args.worlds - 1, count, device=env.device).long()
        mask = torch.zeros(args.worlds, dtype=torch.bool, device=env.device)
        mask[selected] = True
        saved = TaskSnapshot.capture(env)
        unchanged = {name: getattr(env, name)[~mask].clone() for name in fields}
        for repeat in range(args.repeats):
            outputs = {}
            for compact in ([False, True] if repeat % 2 == 0 else [True, False]):
                saved.restore(env)
                env.compact_reset = compact
                torch.cuda.synchronize()
                started = time.monotonic()
                env.reset(mask, variant=variants, randomize=args.randomize)
                torch.cuda.synchronize()
                row = {"selected_worlds": count, "repeat": repeat, "compact": compact,
                       "wall_seconds": time.monotonic() - started,
                       "profile": env.last_reset_profile,
                       "minimum_acceptance_steps": int(env.settling_steps[mask].min()),
                       "maximum_acceptance_steps": int(env.settling_steps[mask].max()),
                       "all_selected_accepted": bool(env.reset_ready[mask].all())}
                for name, value in unchanged.items():
                    torch.testing.assert_close(getattr(env, name)[~mask], value, atol=0, rtol=0)
                assert row["all_selected_accepted"]
                row["unselected_state_exactly_preserved"] = True
                outputs[compact] = {name: getattr(env, name)[mask].clone() for name in fields}
                outputs[compact]["generator"] = env.generator.get_state().clone()
                report["results"].append(row)
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(row), flush=True)
            torch.testing.assert_close(outputs[False]["generator"], outputs[True]["generator"],
                                       atol=0, rtol=0)
            differences = {
                name: float((left.to(torch.float64)
                             - outputs[True][name].to(torch.float64)).abs().max())
                for name, left in outputs[False].items()}
            report.setdefault("comparisons", []).append({
                "count": count, "repeat": repeat, "max_absolute_difference": differences,
                "speedup": report["results"][-2]["wall_seconds"]
                / report["results"][-1]["wall_seconds"] if repeat % 2 == 0
                else report["results"][-1]["wall_seconds"] / report["results"][-2]["wall_seconds"]})
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
