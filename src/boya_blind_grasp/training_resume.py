"""Restore cumulative run evidence without treating restarted episodes as a replay."""

import json
from pathlib import Path


def load_training_history(checkpoint_path, progress, variants):
    """Require metrics and per-variant counts to match this exact checkpoint.

    An older numbered checkpoint cannot inherit outcomes from a newer policy.
    Failing explicitly is safer than silently duplicating or discarding episodes.
    """
    source = Path(checkpoint_path).resolve().parent
    metrics = (source / "metrics.jsonl").read_text()
    rows = [json.loads(line) for line in metrics.splitlines()]
    if (not rows or not metrics.endswith("\n")
            or any(rows[-1].get(key) != value for key, value in progress.items())):
        raise ValueError("Resume metrics do not match checkpoint progress")
    if (any(b["iterations"] <= a["iterations"] for a, b in zip(rows, rows[1:]))
            or any(b["wall_seconds"] < a["wall_seconds"] for a, b in zip(rows, rows[1:]))):
        raise ValueError("Resume metric history must have increasing updates and time")
    outcomes = json.loads((source / "per_variant_training_outcomes.json").read_text())
    expected = [(v.object_id, v.scale) for v in variants]
    if [(v["object_id"], v["scale"]) for v in outcomes] != expected:
        raise ValueError("Resume outcome variants differ from the current object bank")
    counters = ("episodes", "successful_episodes", "fallen_episodes", "unreachable_episodes")
    for row in outcomes:
        if any(type(row[key]) is not int or row[key] < 0 for key in counters):
            raise ValueError("Resume outcome counts must be nonnegative integers")
        if (row["successful_episodes"] > row["episodes"]
                or row["fallen_episodes"] + row["unreachable_episodes"] > row["episodes"]):
            raise ValueError("Resume per-variant outcome counts are inconsistent")
    if any(sum(row[key] for row in outcomes) != progress[key] for key in counters):
        raise ValueError("Resume outcomes do not match checkpoint progress")
    return metrics, outcomes, rows[-1]["wall_seconds"]
