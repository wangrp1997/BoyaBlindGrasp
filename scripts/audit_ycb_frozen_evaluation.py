"""Replay saved online teacher outputs and audit completed YCB evaluation trials."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from boya_blind_grasp.networks import Teacher
from boya_blind_grasp.training_dashboard import atomic_json
from scripts.evaluate_ycb_frozen import existing_result, policy_digest, validate_protocol


def audit(root, pilot=False):
    torch.set_num_threads(1)
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    validate_protocol(root, protocol, trials)
    checkpoint = torch.load(root / "teacher.pt", map_location="cpu", weights_only=False)
    policy = Teacher(checkpoint["interface"]["contact_links"]).eval().requires_grad_(False)
    policy.load_state_dict(checkpoint["model"])
    parameter_hash = policy_digest(policy)
    rows = []
    records = []
    for trial in trials:
        directory = root / "episodes" / trial["trial_id"]
        if not (directory / "result.json").exists():
            continue
        result = existing_result(directory / "result.json", trial, protocol)
        records.append(result)
        if result["status"] != "valid":
            continue
        with np.load(directory / "trajectory.npz", allow_pickle=False) as saved:
            data = {k: saved[k] for k in saved.files}
        assert np.isfinite(data["qpos"]).all() and np.isfinite(data["qvel"]).all()
        assert np.all(np.diff(data["time"]) > 0)
        assert data["time"][-1] <= 30 + 0.084 + 1e-9
        assert bool(data["success"].any()) == result["success"]
        assert result["frozen_parameter_sha256"] == parameter_hash
        assert result["initial"]["mass_multiplier"] == 1.0
        assert result["initial"]["gain_multiplier"] == 1.0
        assert result["initial"]["speed_multiplier"] == 1.0
        memory = torch.zeros((1, 1, 256))
        predictions = []
        with torch.inference_mode():
            for observation in torch.tensor(data["actor_observation"]):
                hidden, memory = policy.actor_gru(observation[None, None], memory)
                predictions.append(policy.actor(hidden)[0, 0].numpy().copy())
        prediction_error = float(abs(np.asarray(predictions) - data["raw_policy_mean"]).max())
        assert prediction_error == 0.0
        limits = np.asarray(result["action_finger_limits"], dtype=np.float32)
        raw = data["raw_policy_mean"]
        expected = np.concatenate(
            [
                limits[:, 0] + (np.tanh(raw[:, :16]) + 1) * 0.5 * (limits[:, 1] - limits[:, 0]),
                expit(raw[:, 16:]),
            ],
            axis=-1,
        )
        decode_error = float(abs(expected - data["action"]).max())
        assert decode_error < 2e-6
        distance = np.linalg.norm(data["object"] - result["initial"]["goal"], axis=-1)
        assert abs(distance.min() - result["minimum_goal_distance_m"]) < 1e-9
        if result["success"]:
            assert result["maximum_hold_seconds"] >= 2.0
            assert result["first_success_seconds"] <= 30.0
            assert distance.min() < 0.1
        else:
            assert result["first_success_seconds"] is None
            assert result["end_reason"] in ("time_limit", "fallen", "unreachable")
        rows.append(
            dict(
                trial_id=trial["trial_id"],
                online_actor_max_error=prediction_error,
                independently_decoded_action_max_error=decode_error,
                success=result["success"],
            )
        )
    if pilot:
        assert protocol["pilot"] and len(records) == len(rows) == 6
        controls = [r for r in records if r["trial_id"].startswith("control_sugar_")]
        assert len(controls) == 2 and all(r["success"] for r in controls)
        paths = [root / "episodes" / r["trial_id"] / "trajectory.npz" for r in controls]
        with np.load(paths[0]) as first, np.load(paths[1]) as second:
            for key in first.files:
                assert np.array_equal(first[key], second[key]), key
        sugar_poses = [
            r["initial"]["object_pose"]
            for r in records
            if r["object_id"] == "004_sugar_box" and r["randomize_pose"]
        ]
        assert len(sugar_poses) == 2 and not np.allclose(sugar_poses[0], sugar_poses[1])
    return dict(
        protocol_sha256=protocol["identity_sha256"],
        completed=len(records),
        valid_traces_replayed=len(rows),
        pilot_controls_bitwise_equal=pilot,
        pilot_randomized_poses_differ=pilot,
        model_unchanged=policy_digest(policy) == parameter_hash,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.pilot)
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
