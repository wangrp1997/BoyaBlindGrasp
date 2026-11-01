"""Independently replay recurrent teacher predictions and decode saved actions."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.special import expit

from boya_blind_grasp.networks import Teacher
from boya_blind_grasp.robot import FINGER_JOINTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    audits = []
    for group in ("single_support", "multistable"):
        for path in sorted((args.root / (group + "_cpu")).glob("*/report.json")):
            report = json.loads(path.read_text())
            checkpoint = Path(report["case"]["checkpoint"])
            assert (
                hashlib.sha256(checkpoint.read_bytes()).hexdigest() == report["checkpoint_sha256"]
            )
            cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
            links = cp["model"]["actor_gru.weight_ih_l0"].shape[1] - 19
            policy = Teacher(links).eval().requires_grad_(False)
            policy.load_state_dict(cp["model"])
            std = policy.log_std.clamp(-5, 2).exp().numpy()
            assert report["frozen_network_hash_before"] == report["frozen_network_hash_after"]
            assert len({x["initial_integration_sha256"] for x in report["results"]}) == 1
            assert len({tuple(x["fixed_production_object_goal"]) for x in report["results"]}) == 1
            case_audit = dict(
                group=group,
                object_id=report["case"]["object_id"],
                support_pose=report["case"]["support_pose"],
                rows=[],
            )
            sugar = {}
            for result in report["results"]:
                mode, branch = result["action_mode"], result["branch"]
                directory = path.parent / mode / branch
                model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
                limits = np.array(
                    [model.jnt_range[model.joint(n).id] for n in FINGER_JOINTS], dtype=np.float32
                )
                with np.load(directory / "trajectory.npz", allow_pickle=False) as saved:
                    data = {k: saved[k] for k in saved.files}
                assert np.isfinite(data["qpos"]).all() and np.isfinite(data["qvel"]).all()
                assert np.all(np.diff(data["time"]) > 0)
                assert result["failure"] is None
                assert bool(data["success"].any()) == result["success"]
                with torch.inference_mode():
                    observations = torch.tensor(data["actor_observation"])
                    bulk_hidden, _ = policy.actor_gru(observations[None])
                    bulk_mean = policy.actor(bulk_hidden)[0].numpy()
                    memory = torch.zeros((1, 1, 256))
                    predictions = []
                    for observation in observations:
                        hidden, memory = policy.actor_gru(observation[None, None], memory)
                        predictions.append(policy.actor(hidden)[0, 0].numpy().copy())
                    independently_replayed_mean = np.asarray(predictions)
                prediction_error = float(
                    abs(independently_replayed_mean - data["raw_policy_mean"]).max()
                )
                assert prediction_error == 0.0, prediction_error
                bulk_error = float(abs(bulk_mean - data["raw_policy_mean"]).max())
                raw = data["raw_policy_mean"] + data["policy_noise"] * std
                expected = np.concatenate(
                    [
                        limits[:, 0]
                        + (np.tanh(raw[:, :16]) + 1) * 0.5 * (limits[:, 1] - limits[:, 0]),
                        expit(raw[:, 16:]),
                    ],
                    axis=-1,
                )
                decode_error = float(abs(expected - data["action"]).max())
                assert decode_error < 2e-6, decode_error
                distance = np.linalg.norm(
                    data["object"] - result["fixed_production_object_goal"], axis=-1
                )
                assert abs(distance.min() * 1000 - result["minimum_goal_distance_mm"]) < 0.001
                if case_audit["object_id"] == "004_sugar_box":
                    if mode not in sugar:
                        sugar[mode] = data
                    else:
                        for key in ("qpos", "qvel", "action", "actor_observation"):
                            assert np.array_equal(sugar[mode][key], data[key]), key
                case_audit["rows"].append(
                    dict(
                        mode=mode,
                        replayed_frozen_actor_max_logit_error=prediction_error,
                        bulk_sequence_vs_online_max_logit_error=bulk_error,
                        independently_decoded_action_max_error=decode_error,
                        finite=True,
                        original_success_trace_matches_report=True,
                        **result,
                    )
                )
            audits.append(case_audit)
    assert len(audits) == 11, len(audits)
    assert sum(len(x["rows"]) for x in audits) == 44
    result = dict(
        cases=11,
        episodes=44,
        paired_initial_state_hashes_match=True,
        original_fixed_goals_preserved=True,
        sugar_negative_control_trajectories_bitwise_equal=True,
        audits=audits,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Verified 44 actual teacher traces, recurrent actor replay, action decoding, "
        "11 common initial states, fixed goals and bitwise sugar negative controls"
    )


if __name__ == "__main__":
    main()
