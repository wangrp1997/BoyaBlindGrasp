"""Render recorded MuJoCo joint states; no dynamics changes or interpolation."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-time", type=float, default=3.6)
    args = parser.parse_args()
    model = mujoco.MjModel.from_binary_path(str(args.model))
    data = mujoco.MjData(model)
    arrays = np.load(args.trajectory)
    times, qpos = arrays["time"], arrays["qpos"]
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    model.vis.headlight.ambient[:] = 0.35
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    camera.lookat[:] = data.xpos[model.body("object").id] + [0, 0, 0.07]
    camera.distance, camera.azimuth, camera.elevation = 0.85, 145, -22
    renderer = mujoco.Renderer(model, height=720, width=960)
    ffmpeg = Path(__file__).resolve().parents[1] / ".venv/bin/ffmpeg"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-pix_fmt", "rgb24", "-s", "960x720", "-r", "25", "-i", "-", "-an",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for time in np.arange(0, times[-1], 1 / 25):
            index = max(0, int(np.searchsorted(times, time, side="right") - 1))
            data.qpos[:] = qpos[index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frame = renderer.render()
            process.stdin.write(frame.tobytes())
            if abs(time - args.preview_time) < 0.01:
                from PIL import Image
                Image.fromarray(frame).save(args.output.with_suffix(".png"))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg failed")
    renderer.close()
    print(args.output)


if __name__ == "__main__":
    main()
