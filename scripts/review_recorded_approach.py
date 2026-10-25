"""Inspect the saved approach, engagement and object motion without resimulation."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.visualization import render_option


def reconstruct_random_draws(config, protocol, world, steps):
    """Same independent task RNG draws as reset/step; no dynamics replay.

    Valid only for one training reset, followed by steps without more resets.
    Actor sampling uses another RNG. Validate variant and reach offset below.
    """
    device = "cuda:0"
    worlds = protocol["worlds"]
    generator = torch.Generator(device=device).manual_seed(protocol["seed"])

    def uniform(shape):
        return torch.rand(shape, device=device, generator=generator)

    variant = torch.randint(
        protocol["object_variants"], (worlds,), device=device, generator=generator
    )
    multipliers = {}
    for name in ("mass_multiplier", "gain_multiplier", "speed_multiplier"):
        low, high = config["randomization"][name]
        multipliers[name] = float((low + (high - low) * uniform((worlds,)))[world])
    xy = torch.tensor(config["task"]["spawn_xy"], device=device) + (
        uniform((worlds, 2)) * 2 - 1
    ) * torch.tensor(config["task"]["spawn_halfwidth"], device=device)
    uniform((worlds, 2))  # Initial object roll/pitch.
    uniform((worlds,))  # Initial object yaw.
    offset = torch.tensor(config["task"]["object_in_palm"], device=device) + (
        uniform((worlds, 3)) * 2 - 1
    ) * torch.tensor(config["randomization"]["palm_offset_halfwidth"], device=device)
    events = []
    policy_dt = config["task"]["physics_dt"] * config["task"]["policy_steps"]
    for step in range(steps):
        disturbed = uniform((worlds,)) < config["randomization"]["disturbance_probability"]
        impulse = torch.randn((worlds, 3), device=device, generator=generator)
        impulse *= config["randomization"]["disturbance_velocity"]
        if bool(disturbed[world]):
            events.append({"policy_step": step, "time_s": step * policy_dt,
                           "delta_v_m_s": impulse[world].cpu().tolist()})
    return {
        "variant": int(variant[world]), "offset": offset[world].cpu().numpy(),
        "spawn_xy": xy[world].cpu().tolist(), "multipliers": multipliers, "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    report = json.loads((args.capture / "capture_report.json").read_text())
    peak = report["peak"]
    with np.load(args.capture / "peak_world_motion.npz", allow_pickle=False) as saved:
        motion = {key: saved[key] for key in saved.files}
    if (np.diff(motion["time"]) <= 0).any():
        raise ValueError("RNG reconstruction requires a clip without episode resets")
    bank = ObjectBank(protocol["data_root"], config, object_ids=[peak["object_id"]],
                      scales=[peak["scale"]])
    env = PaperTaskEnv(bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    random = reconstruct_random_draws(
        config, protocol, peak["world"], report["recorded_policy_steps"]
    )
    env.data.qpos[:] = motion["initial_qpos"]
    mujoco.mj_kinematics(env.model, env.data)
    rotation = env.data.site_xmat[env.index.palm_site].reshape(3, 3)
    estimate = motion["initial_qpos"][env.index.object_qpos:env.index.object_qpos + 3]
    expected_goal = estimate - rotation @ random["offset"]
    goal_error = float(np.max(np.abs(expected_goal - motion["goal"][0])))
    if random["variant"] != peak["variant"] or goal_error > 2e-6:
        raise AssertionError("Reconstructed task random draws do not match saved reset")
    random["offset"] = random["offset"].tolist()
    random["reach_goal_max_error_m"] = goal_error
    engaged_at = int(np.flatnonzero(motion["engaged"])[0])
    lift_at = np.flatnonzero(motion["phase"])
    first_contact = None
    # Inspect geometry from the saved poses, not another dynamics trajectory.
    for index in range(0, len(motion["qpos"]), 2):
        env.data.qpos[:] = motion["qpos"][index]
        mujoco.mj_forward(env.model, env.data)
        contacts = []
        for contact in env.data.contact:
            bodies = env.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if env.index.object_body in bodies and np.all(bodies > 0):
                contacts.append(float(contact.dist))
        if contacts:
            first_contact = {"index": index, "time_s": float(motion["time"][index]),
                             "minimum_distance_m": min(contacts),
                             "source": "CPU geometry on saved GPU pose; 2 ms sampling"}
            break
    times = [0.001, 1.5, float(motion["time"][engaged_at]), 2.0, 2.5, peak["time_s"]]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    canvas = Image.new("RGB", (2160, 1040), (20, 24, 30))
    summaries = []
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.12, 0.13, 0.9]
    camera.distance, camera.azimuth, camera.elevation = 1.05, 135, -28
    with mujoco.Renderer(env.model, height=440, width=720) as renderer:
        for panel, t in enumerate(times):
            index = int(np.argmin(abs(motion["time"] - t)))
            env.data.qpos[:] = motion["qpos"][index]
            mujoco.mj_forward(env.model, env.data)
            palm = env.data.site_xpos[env.index.palm_site].copy()
            q = env.data.qpos[env.index.finger_qpos]
            deviation = float(np.rad2deg(np.max(abs(q - env.open_pose))))
            summary = {
                "time_s": float(motion["time"][index]),
                "engaged": bool(motion["engaged"][index]),
                "phase": "lift" if motion["phase"][index] else "reach",
                "palm_estimate_distance_m": float(np.linalg.norm(palm - estimate)),
                "finger_max_deviation_from_open_deg": deviation,
                "index_flexion_deg": np.rad2deg(q[[5, 6]]).tolist(),
            }
            summaries.append(summary)
            renderer.update_scene(env.data, camera=camera, scene_option=render_option())
            x, y = (panel % 3) * 720, (panel // 3) * 520
            canvas.paste(Image.fromarray(renderer.render().copy()), (x, y + 80))
            draw = ImageDraw.Draw(canvas)
            draw.text((x + 10, y + 10),
                      f"t={summary['time_s']:.3f}s | engage={int(summary['engaged'])} | "
                      f"{summary['phase'].upper()}", font=font, fill="white")
            draw.text((x + 10, y + 43),
                      f"Index flexion: {summary['index_flexion_deg'][0]:.1f}, "
                      f"{summary['index_flexion_deg'][1]:.1f} deg | saved pose",
                      font=font, fill="#ffcc79")
    canvas.save(args.output / "approach_sequence.png")
    result = {
        "source_capture": str(args.capture), "source_motion_sha256": report["motion_sha256"],
        "script_sha256": sha256(Path(__file__)), "random_draw_reconstruction": random,
        "first_engaged_s": float(motion["time"][engaged_at]),
        "first_lift_s": float(motion["time"][lift_at[0]]) if len(lift_at) else None,
        "first_robot_object_contact_geometry": first_contact,
        "max_unengaged_finger_error_rad": float(np.max(abs(
            motion["qpos"][~motion["engaged"]][:, env.index.finger_qpos] - env.open_pose
        ))),
        "object_first_ms_speed_m_s": float(np.linalg.norm(
            motion["qvel"][0, env.index.object_dof:env.index.object_dof + 3]
        )),
        "panels": summaries,
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
