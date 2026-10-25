"""Observe a surface-point candidate and retain a full deep-contact task snapshot.

Both predicates run on the same original GPU contacts; only the original one
produces training reward. No physical or control parameter is modified.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import probe_contact_surface_points as probe
import record_training_demo as demo
import warp as wp

from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.reward_audit import BoundaryRewardAudit


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    args, _ = parser.parse_known_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "source_at_run/scripts"
    source.mkdir(parents=True, exist_ok=True)
    for path in (Path(__file__), Path(probe.__file__)):
        shutil.copy2(path, source / path.name)
    if "--audit-reward-contacts" not in sys.argv:
        sys.argv.append("--audit-reward-contacts")
    original = BoundaryRewardAudit.capture
    observers = []
    peak = 0.005  # Snapshot trigger only, not a physics/reward/acceptance threshold.
    snapshot, event = None, None

    def capture(audit, result):
        nonlocal peak, snapshot, event
        original(audit, result)
        if not hasattr(audit, "surface_probe"):
            audit.surface_probe = BoundaryRewardAudit(audit.env)
            observers.append(audit)
        env = audit.env
        positions = probe.hand_surface_positions(env)
        candidate = probe.classify(env, wp.from_torch(positions, dtype=wp.vec3),
                                   audit.surface_probe)
        row = audit.rows[-1]
        for name, values in candidate.items():
            row[f"surface_{name}"] = values
        maximum = float(row["accepted_depth_m"].max())
        if maximum > peak:
            peak = maximum
            snapshot = TaskSnapshot.capture(env)
            world, link = np.unravel_index(row["accepted_depth_m"].argmax(),
                                          row["accepted_depth_m"].shape)
            variant = int(row["variant"][world])
            event = {"policy_boundary": len(audit.rows) - 1, "world": int(world),
                     "link_index": int(link),
                     "link_name": env.reference.model.body(env.index.contact_bodies[link]).name,
                     "object": env.bank.metadata["objects"][variant],
                     "elapsed_s": float(row["elapsed"][world]),
                     "midpoint_depth_mm": maximum * 1000,
                     "surface_accepts_same_link": bool(candidate["inner"][world, link]),
                     "surface_depth_mm_on_same_link": float(
                         candidate["accepted_depth_m"][world, link] * 1000),
                     "original_reward_terms": row["reward_terms"][world].tolist()}
            print(json.dumps({"deep_contact_snapshot_replaced": event}), flush=True)

    BoundaryRewardAudit.capture = capture
    try:
        demo.main()
    finally:
        if snapshot is not None:
            snapshot.save(args.output / "surface_peak_snapshot.npz")
            (args.output / "surface_peak_event.json").write_text(json.dumps(event, indent=2) + "\n")
        if observers:
            rows = observers[0].rows
            old = np.stack([r["inner"] > 0 for r in rows])
            new = np.stack([r["surface_inner"] for r in rows])
            old_depth = np.stack([r["accepted_depth_m"] for r in rows])
            new_depth = np.stack([r["surface_accepted_depth_m"] for r in rows])
            report = {
                "kind": __doc__, "world_boundary_samples": int(np.prod(old.shape[:2])),
                "midpoint_accepted_link_samples": int(old.sum()),
                "surface_accepted_link_samples": int(new.sum()),
                "removed_link_samples": int((old & ~new).sum()),
                "added_link_samples": int((~old & new).sum()),
                "max_depth_mm_midpoint": float(old_depth.max() * 1000),
                "max_depth_mm_surface": float(new_depth.max() * 1000),
                "deep_bins": {}, "deepest_original_event": event,
                "production_reward_changed": False,
            }
            for mm in (2, 5, 10):
                original_deep = old & (old_depth > mm / 1000)
                report["deep_bins"][str(mm)] = {
                    "original_deep_link_samples": int(original_deep.sum()),
                    "original_deep_link_samples_removed": int((original_deep & ~new).sum()),
                    "candidate_deep_link_samples": int((new & (new_depth > mm / 1000)).sum())}
            (args.output / "surface_candidate_summary.json").write_text(
                json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
