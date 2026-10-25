"""Save one exact reward-boundary state for a CPU/Warp collision comparison.

This observer does not change actions, rewards, model parameters or task RNG.
The snapshot includes all allocated worlds so original geom/mesh IDs remain valid.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import record_training_demo as demo

from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.reward_audit import BoundaryRewardAudit


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--capture-boundary", type=int, default=31)
    args, rest = parser.parse_known_args()
    if args.capture_boundary < 0:
        parser.error("Nonnegative boundary required")
    sys.argv = [sys.argv[0], *rest]
    if "--audit-reward-contacts" not in sys.argv:
        sys.argv.append("--audit-reward-contacts")
    original = BoundaryRewardAudit.capture

    def capture(audit, result):
        original(audit, result)
        if len(audit.rows) - 1 != args.capture_boundary:
            return
        env, row = audit.env, audit.rows[-1]
        depth = row["depth_m"][:, 2]  # Category order is fixed by BoundaryRewardAudit.export.
        world = int(np.argmax(depth))
        variant = int(row["variant"][world])
        output = Path(sys.argv[sys.argv.index("--output") + 1])
        event = {
            "policy_boundary": args.capture_boundary,
            "world": world,
            "object": env.bank.metadata["objects"][variant],
            "elapsed_s": float(row["elapsed"][world]),
            "GPU_hand_object_depth_max_mm": float(depth[world] * 1000),
            "original_reward_terms": row["reward_terms"][world].tolist(),
            "target_world_3143_depth_mm": float(depth[3143] * 1000) if env.worlds > 3143 else None,
            "diagnostic_only": True,
        }
        (output / "surface_peak_event.json").write_text(json.dumps(event, indent=2) + "\n")
        print(json.dumps({"capturing_exact_boundary": event}), flush=True)
        snapshot = TaskSnapshot.capture(env)
        snapshot.save(output / "surface_peak_snapshot.npz")
        source = output / "source_at_run/scripts"
        source.mkdir(parents=True, exist_ok=True)
        shutil.copy2(__file__, source / Path(__file__).name)
        print(json.dumps({"boundary_snapshot_saved": str(output)}), flush=True)

    BoundaryRewardAudit.capture = capture
    try:
        demo.main()
    finally:
        BoundaryRewardAudit.capture = original


if __name__ == "__main__":
    main()
