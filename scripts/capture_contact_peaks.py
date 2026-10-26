"""Retain actual single-world contact states whenever diagnostic depth peaks grow.

These compact files preserve geometry and load state, not the whole task/RNG or
PPO continuation. Peak triggers never affect physics, actions, rewards or reset.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import record_training_demo as demo
import warp as wp

from boya_blind_grasp.reward_audit import BoundaryRewardAudit


def save_world(env, output, row, boundary, world, category, value):
    folder = output / "contact_peaks" / f"{category}_{boundary:03d}_{world}"
    folder.mkdir(parents=True, exist_ok=False)
    data = env.physics.data
    count = int(wp.to_torch(data.nacon)[0])
    selected = wp.to_torch(data.contact.worldid)[:count] == world
    arrays = {}
    for name in ("qpos", "qvel", "ctrl", "qacc", "qacc_warmstart", "qfrc_constraint",
                 "qfrc_actuator", "qfrc_applied", "xfrc_applied", "xpos", "xmat",
                 "geom_xpos", "geom_xmat"):
        if hasattr(data, name):
            arrays["data." + name] = wp.to_torch(getattr(data, name))[
                world:world + 1].cpu().numpy().copy()
    for name, tensor in env.model_fields.items():
        arrays["model." + name] = tensor[world:world + 1].cpu().numpy().copy()
    arrays["data.nacon"] = np.array([int(selected.sum())], dtype=np.int32)
    arrays["data.contact.worldid"] = np.zeros(int(selected.sum()), dtype=np.int32)
    for name in ("geom", "dist", "pos", "frame", "efc_address", "dim"):
        if hasattr(data.contact, name):
            arrays["data.contact." + name] = wp.to_torch(getattr(data.contact, name))[
                :count][selected].cpu().numpy().copy()
    np.savez_compressed(folder / "surface_peak_snapshot.npz", **arrays)
    variant = int(row["variant"][world])
    event = {
        "policy_boundary": boundary, "world": world, "snapshot_world": 0,
        "object": env.bank.metadata["objects"][variant],
        "elapsed_s": float(row["elapsed"][world]), "category": category,
        "trigger_depth_mm": value * 1000,
        "GPU_hand_object_depth_max_mm": float(row["depth_m"][world, 2] * 1000),
        "original_reward_terms": row["reward_terms"][world].tolist(),
        "scope": "one-world geometry/load state; not full task/RNG/PPO replay",
    }
    (folder / "surface_peak_event.json").write_text(json.dumps(event, indent=2) + "\n")
    for name in ("configuration.json", "protocol.json"):
        shutil.copy2(output / name, folder / name)
    return event, str(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--peak-trigger-mm", type=float, default=5.0)
    args, remaining = parser.parse_known_args()
    if args.peak_trigger_mm < 0:
        parser.error("Nonnegative diagnostic trigger required")
    sys.argv = [sys.argv[0], *remaining]
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    output.mkdir(parents=True, exist_ok=True)
    if "--audit-reward-contacts" not in sys.argv:
        sys.argv.append("--audit-reward-contacts")
    original = BoundaryRewardAudit.capture
    peaks = {name: args.peak_trigger_mm / 1000
             for name in ("hand_object", "accepted_hand_object", "object_table")}
    saved = {}
    accepted_events = []

    def capture(audit, result):
        original(audit, result)
        row, env = audit.rows[-1], audit.env
        candidates = {"hand_object": row["depth_m"][:, 2],
                      "accepted_hand_object": row["accepted_depth_m"].max(-1),
                      "object_table": row["depth_m"][:, 0]}
        for category, depths in candidates.items():
            world = int(np.argmax(depths))
            value = float(depths[world])
            if value <= peaks[category]:
                continue
            peaks[category] = value
            event, folder = save_world(env, output, row, len(audit.rows) - 1,
                                       world, category, value)
            saved[category] = {"event": event, "capture": folder}
            (output / "contact_peak_index.json").write_text(json.dumps(saved, indent=2) + "\n")
            print(json.dumps({"compact_contact_peak_saved": saved[category]}), flush=True)
        # Retain every deep accepted event, including those below a previous
        # global maximum. Otherwise the second worst world can lose its state.
        accepted_deep = candidates["accepted_hand_object"] > args.peak_trigger_mm / 1000
        for world in np.flatnonzero(accepted_deep):
            world = int(world)
            current = saved.get("accepted_hand_object")
            boundary = len(audit.rows) - 1
            if (current is not None and current["event"]["world"] == world
                    and current["event"]["policy_boundary"] == boundary):
                item = current
            else:
                event, folder = save_world(env, output, row, boundary, world, "accepted_event",
                                           float(candidates["accepted_hand_object"][world]))
                item = {"event": event, "capture": folder}
            accepted_events.append(item)
        if accepted_events:
            (output / "accepted_contact_index.json").write_text(
                json.dumps(accepted_events, indent=2) + "\n")

    BoundaryRewardAudit.capture = capture
    try:
        demo.main()
    finally:
        BoundaryRewardAudit.capture = original
        source = output / "source_at_run/scripts"
        source.mkdir(parents=True, exist_ok=True)
        shutil.copy2(__file__, source / Path(__file__).name)


if __name__ == "__main__":
    main()
