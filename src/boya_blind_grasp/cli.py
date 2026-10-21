import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .env import BlindGraspEnv, TaskConfig, scripted_action
from .robot import ARM_JOINTS, FINGER_JOINTS, HAND_JOINTS, MIMIC_JOINTS, repository_root


def inspect():
    root = repository_root()
    manifest = json.loads((root / "assets/manifest.json").read_text())
    for path, expected in manifest["snapshot_sha256"].items():
        if hashlib.sha256((root / "assets" / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Asset hash mismatch: {path}")
    env = BlindGraspEnv()
    model = env.model
    return {
        "mujoco": mujoco.__version__,
        "asset_hashes_verified": len(manifest["snapshot_sha256"]),
        "nq": model.nq,
        "nv": model.nv,
        "actuators": model.nu,
        "mimic_constraints": model.neq,
        "arm_joints": ARM_JOINTS,
        "hand_command_order": HAND_JOINTS,
        "policy_finger_order": FINGER_JOINTS,
        "mimic_pairs": MIMIC_JOINTS,
        "student_observation_dim": 160,
        "policy_action_dim": 17,
        "teacher_observation_dim": len(env.teacher_observation()),
        "critic_observation_dim": len(env.critic_observation()),
        "physics_dt": env.config.physics_dt,
        "policy_dt": env.config.policy_dt,
        "initial_palm_position": env.data.site_xpos[env.index.palm_site].tolist(),
        "status": "bootstrap physics and interfaces; no trained grasp policy",
    }


def rollout(args):
    cfg = TaskConfig(episode_seconds=args.seconds)
    env = BlindGraspEnv(config=cfg)
    trajectory = []
    info = {}
    max_velocity = 0.0
    for _ in range(int(np.ceil(args.seconds / cfg.policy_dt))):
        # A timed score probes the controller only; no learned gamma is available yet.
        action = scripted_action(env, score=0.8 if env.elapsed > 3 else 0.0)
        _, reward, _, truncated, info = env.step(action)
        max_velocity = max(max_velocity, float(np.max(np.abs(env.data.qvel))))
        trajectory.append(
            {
                "time": env.elapsed,
                "reward": reward,
                **info,
                "object_position": env.data.xpos[env.index.object_body].tolist(),
            }
        )
        if truncated:
            break
    report = {
        "kind": "scripted_diagnostic",
        "steps": len(trajectory),
        "simulation_seconds": env.elapsed,
        "final": trajectory[-1],
        "maximum_abs_qvel_at_policy_samples": max_velocity,
        "simulator_warning_count": sum(int(w.number) for w in env.data.warning),
        "trajectory": trajectory,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return {k: v for k, v in report.items() if k != "trajectory"}


def render(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    env = BlindGraspEnv()
    env.model.vis.global_.offwidth = 960
    env.model.vis.global_.offheight = 720
    with mujoco.Renderer(env.model, height=720, width=960) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [-0.35, 0, 0.45]
        camera.distance, camera.azimuth, camera.elevation = 1.6, 135, -25
        renderer.update_scene(env.data, camera=camera)
        pixels = renderer.render()
    # PNG without a Pillow dependency.
    import struct
    import zlib

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", pixels.shape[1], pixels.shape[0], 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return {"image": str(args.output)}


def main():
    parser = argparse.ArgumentParser(description="Boya blind grasp research bootstrap")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    run = sub.add_parser("rollout")
    run.add_argument("--seconds", type=float, default=5.0)
    run.add_argument("--output", type=Path)
    picture = sub.add_parser("render")
    picture.add_argument("--output", type=Path, default=Path("runs/initial_scene.png"))
    video = sub.add_parser("record")
    video.add_argument("--seconds", type=float, default=10.0)
    video.add_argument("--fps", type=int, default=30)
    video.add_argument("--output", type=Path, default=Path("runs/motion_demo.mp4"))
    warp = sub.add_parser("warp-smoke")
    warp.add_argument("--worlds", type=int, default=8)
    warp.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect()
    elif args.command == "rollout":
        if args.seconds <= 0:
            parser.error("--seconds must be positive")
        result = rollout(args)
    elif args.command == "render":
        result = render(args)
    elif args.command == "record":
        from .video import record_video

        result = record_video(args.output, args.seconds, args.fps)
    else:
        from .warp_backend import smoke

        result = smoke(args.worlds, args.steps)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
