"""Record a physical push, failure termination and an explicitly labelled reset.

This is an open-hand reset diagnostic, not a learned policy. One documented
velocity impulse pushes the object; no object states are written again until
the episode has terminated and the ordinary reset starts a new episode.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from boya_blind_grasp.visualization import render_option


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/failure_reset_candidate.toml"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    bank = ObjectBank(args.data_root, config, object_ids=["013_apple"], scales=[1.])
    env = PaperTaskEnv(bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    mujoco.mj_saveModel(env.model, str(args.output / "model.mjb"), None)
    action = np.r_[env.open_pose, 0.]
    rows, events, ticks, episode = [], [], 0, 1
    dt = env.task["physics_dt"]

    def sample():
        rows.append({"time": ticks * dt, "qpos": env.data.qpos.copy(),
                     "qvel": env.data.qvel.copy(), "episode": episode})

    def observe(_):
        nonlocal ticks
        ticks += 1
        if ticks % 8 == 0:
            sample()

    sample()
    # Deliberately strong external push to demonstrate failure handling; not
    # the normal training randomization amplitude and not scripted object motion.
    env.data.qvel[env.index.object_dof + 1] += 2.8
    failure = None
    for _ in range(100):
        _, _, terminated, _, info = env.step(action, observer=observe)
        if terminated:
            failure = info["failure_reason_name"]
            events.append({"time": ticks * dt, "episode": episode, "reason": failure,
                           "success": info["success"]})
            break
    if failure is None:
        raise RuntimeError("Diagnostic push did not produce a terminal failure; reset refused")
    reset_started = time.monotonic()
    env.reset(variant=0, randomize=False)
    reset_seconds = time.monotonic() - reset_started
    episode = 2
    ticks += 1
    sample()
    for _ in range(24):
        env.step(action, observer=observe)
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(args.output / "trajectory.npz", **arrays)
    report = {"scope": __doc__, "failure": failure, "events": events,
              "new_episode": 2, "settled_before_new_episode": env.reset_ready,
              "reset_wall_seconds": reset_seconds, "impulse_delta_v_m_s": [0., 2.8, 0.],
              "learned_policy": False, "assisted_success_count": 0,
              "script_sha256": sha256(__file__), "configuration": config}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    model = env.model
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 450
    model.vis.headlight.ambient[:] = .4
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.2, .4, .55]
    camera.distance, camera.azimuth, camera.elevation = 1.65, 135, -28
    fontpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title, font = [ImageFont.truetype(fontpath, size) for size in (23, 18)]
    option, fps = render_option(), 24
    video = args.output / "reset_demo.mp4"
    command = [str(repository_root() / ".venv/bin/ffmpeg"), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x550", "-r", str(fps),
               "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
               "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with mujoco.Renderer(model, height=450, width=800) as renderer:
        def frame(at):
            i = max(0, int(np.searchsorted(arrays["time"], at, side="right") - 1))
            data.qpos[:], data.qvel[:] = arrays["qpos"][i], arrays["qvel"][i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            canvas = Image.new("RGB", (800, 550), "#132131")
            canvas.paste(Image.fromarray(renderer.render().copy()), (0, 65))
            draw = ImageDraw.Draw(canvas)
            text = ("回合1：一次外部推动，随后自然运动" if arrays["episode"][i] == 1
                    else "回合2：环境已捡回并落稳，开始新回合")
            draw.text((12, 7), text, font=title, fill="white")
            draw.text((12, 38), f"脚本复位诊断 · {at:.2f}s · 复位切换无插值", font=font,
                      fill="#bfcee0")
            draw.text((12, 520), "环境辅助不计自主抓取成功；没有同回合瞬移救回。", font=font,
                      fill="#cce0ef")
            return canvas

        frame(events[0]["time"] + .2).save(args.output / "preview.jpg", quality=88)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for at in np.arange(0., arrays["time"][-1], 1 / fps):
                process.stdin.write(np.asarray(frame(float(at))).tobytes())
            process.stdin.close()
            if process.wait(timeout=60) != 0:
                raise RuntimeError("Encoding failed")
    report.update(video_sha256=sha256(video), video_bytes=video.stat().st_size)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "configuration"}))


if __name__ == "__main__":
    main()
