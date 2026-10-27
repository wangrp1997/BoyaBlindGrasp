"""Compare initial actor poses through the real decoder/PCA pipeline.

All geometry here is kinematically imposed, including the sampled command
paths. No object grasp, physical execution or learning speedup is measured.
"""

import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from render_landmark_correspondence import HandView

from boya_blind_grasp.control import VelocityTarget
from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.gesture_initialization import initialize_teacher_fingers
from boya_blind_grasp.networks import Teacher, decode_action
from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.retargeting import BoyaHandGeometry
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.task import load_config


def summarize(geometry, poses):
    depths = []
    for pose in poses:
        geometry.forward(pose)
        depths.append(geometry.self_penetration()[0])
    return {"samples": len(depths), "over_2mm": sum(d > 0.002 for d in depths),
            "max_depth_m": float(max(depths)), "p95_depth_m": float(np.quantile(depths, 0.95))}


def command_path(config, opening, target):
    controller = VelocityTarget(opening, config["task"]["finger_speed"],
                                config["task"]["slowdown_distance"])
    dt = config["task"]["physics_dt"]
    poses = [opening.copy()]
    for step in range(round(6 / dt)):
        q = controller.step(target, dt)
        if step % round(0.01 / dt) == 0:
            poses.append(q)
    return np.array(poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Positive sample count required")
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config("configs/canondex_wrap_initialization_candidate.toml")
    prior = PosturePrior.load(args.prior, config["prior"]["beta"])
    geometry = BoyaHandGeometry()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    baseline = Teacher(len(geometry.index.contact_bodies), config["ppo"]["initial_log_std"])
    candidate = copy.deepcopy(baseline)
    metadata = initialize_teacher_fingers(candidate, geometry.limits, config, prior)
    full_config = copy.deepcopy(config)
    full_config["teacher_initialization"]["closure_fraction"] = 1.0
    rejected = initialize_teacher_fingers(copy.deepcopy(baseline), geometry.limits,
                                          full_config, prior)
    actor_obs = torch.zeros((1, 1, len(geometry.index.contact_bodies) + 19))
    critic_obs = torch.zeros((1, 1, actor_obs.shape[-1] + 6))
    noise = torch.randn((args.samples, 17))
    opening = np.array([config["pregrasp"][name] for name in FINGER_JOINTS])
    results, mean_poses = {}, {}
    with torch.no_grad():
        for name, model in (("baseline", baseline), ("candidate", candidate)):
            mean = model(actor_obs, critic_obs)[0][0, 0]
            physical = decode_action(mean, geometry.limits).numpy()[:16]
            effective = np.clip(prior.project(physical), *geometry.limits.T)
            sampled = decode_action(mean + noise * model.log_std.exp(), geometry.limits)
            sampled_poses = np.clip(prior.project(sampled.numpy()[:, :16]), *geometry.limits.T)
            mean_poses[name] = effective
            results[name] = {
                "initial_mean_angles_rad": effective.tolist(),
                "mean_pose_geometry": summarize(geometry, [effective]),
                "mean_target_command_path_geometry": summarize(
                    geometry, command_path(config, opening, effective)),
                "sampled_targets_geometry": summarize(geometry, sampled_poses),
                "mean_raw_score": float(mean[-1]),
                "sampled_score_above_gamma_high": int(
                    (sampled[:, -1] > config["task"]["gamma_high"]).sum()),
            }
    source = np.array(metadata["source_template_angles_rad"])
    naive = np.clip(prior.project(source), *geometry.limits.T)
    rejected_pose = np.array(rejected["initial_mean_after_pca_and_clip_rad"])
    report = {
        "kind": "object-independent initial-mean and kinematic geometry audit",
        "script_sha256": sha256(Path(__file__)),
        "prior_sha256": sha256(args.prior),
        "protocol": {"seed": 0, "common_noise_samples": args.samples,
                     "log_std": config["ppo"]["initial_log_std"],
                     "command_path_seconds": 6, "geometry_sample_dt": 0.01,
                     "physics_executed": False, "ppo_updates": 0,
                     "learning_speedup_verified": False},
        "candidate_initialization": metadata,
        "source_template_geometry": summarize(geometry, [source]),
        "naive_full_template_after_pca_geometry": summarize(geometry, [naive]),
        "naive_max_joint_change_rad": float(np.max(np.abs(naive - source))),
        "rejected_full_compensation_geometry": summarize(geometry, [rejected_pose]),
        "results": results,
    }
    # Both panels use the actual CAD; pose imposition is explicitly labeled.
    panels = [("Current actor mean", mean_poses["baseline"]),
              ("Full template + PCA", naive),
              ("Partial-wrap candidate", mean_poses["candidate"]),
              ("CanonDex source pose", source)]
    view = HandView(geometry)
    try:
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
        for row, azimuth in enumerate((225, 45)):
            view.camera.azimuth = azimuth
            for ax, (title, pose) in zip(axes[row], panels):
                view.frame(ax, pose)
                if row == 0:
                    ax.set_title(title, fontsize=11)
        fig.suptitle("Boya CAD: imposed initial poses, two views (no physical grasp)", fontsize=13)
        fig.tight_layout()
        fig.savefig(args.output / "wrap_initialization.png", dpi=130)
        plt.close(fig)
    finally:
        view.close()
    report["preview_sha256"] = sha256(args.output / "wrap_initialization.png")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
