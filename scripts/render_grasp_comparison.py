"""Replay actual CPU diagnostic states side by side; no physics resimulation.

This is a scripted physical diagnostic, not PPO training or a learned grasp.
"""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.visualization import render_option


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["fixed", "fitted"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.modes) not in (2, 3):
        raise ValueError("Expected two or three branches")
    inputs = []
    for mode in args.modes:
        path = args.case / mode
        model = mujoco.MjModel.from_binary_path(str(path / "model.mjb"))
        model.vis.global_.offwidth, model.vis.global_.offheight = 480, 360
        model.vis.headlight.ambient[:] = .4
        model.vis.map.znear = .002
        data = mujoco.MjData(model)
        with np.load(path / "trajectory.npz", allow_pickle=False) as saved:
            motion = {k: saved[k] for k in saved.files}
        if not np.isfinite(motion["qpos"]).all() or not np.all(np.diff(motion["time"]) > 0):
            raise ValueError("Invalid measured trajectory")
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = motion["object"][0] + [-.035, 0., .12]
        camera.distance, camera.azimuth, camera.elevation = .9, 135, -27
        report = json.loads((path / "report.json").read_text())
        inputs.append((mode, model, data, motion, camera, report))
    fontpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title, font, small = [ImageFont.truetype(fontpath, n) for n in (22, 18, 15)]
    labels = {"fixed": "固定初始目标", "fitted": "局部几何适配目标",
              "tracked": "直接连续追踪", "retreat": "先退让再重新接近"}
    duration = min(float(r[3]["time"][-1]) for r in inputs)
    fps, width, height = 24, 480 * len(inputs), 476
    option = render_option()
    renderers = [mujoco.Renderer(r[1], height=360, width=480) for r in inputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def frame(at):
        canvas = Image.new("RGB", (width, height), "#121d2b")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 5), f"{args.case.name} · 同初始状态 · 真实动力学 · {at:.2f}s",
                  font=title, fill="white")
        note = ("共同一次 Δv=1.1m/s 推动；之后自然动力学；非抓取成功测试"
                if "retreat" in args.modes else
                "相同对象专用手指动作，仅掌心目标不同；脚本诊断，非学习策略")
        draw.text((12, 37), note,
                  font=small, fill="#bccde0")
        for slot, (mode, model, data, motion, camera, report) in enumerate(inputs):
            i = max(0, int(np.searchsorted(motion["time"], at, side="right") - 1))
            data.qpos[:], data.qvel[:] = motion["qpos"][i], motion["qvel"][i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            renderers[slot].update_scene(data, camera=camera, scene_option=option)
            x = slot * 480
            canvas.paste(Image.fromarray(renderers[slot].render().copy()), (x, 86))
            draw.text((x + 12, 61), labels.get(mode, mode), font=font, fill="#f0f5ff")
            if "longest_valid_hold_seconds" in report:
                text = (f"{motion['phase'][i]} · 最长有效保持"
                        f" {report['longest_valid_hold_seconds']:.2f}s")
            else:
                text = (f"{motion['phase'][i]} · 最终位移"
                        f" {report['final_horizontal_displacement_mm']:.1f}mm")
            draw.text((x + 12, 450), text, font=small, fill="#c1d7e8")
        return canvas

    frames = np.arange(0., duration, 1 / fps)
    command = [str(repository_root() / ".venv/bin/ffmpeg"), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-threads", "2", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags",
               "+faststart", str(args.output)]
    try:
        frame(min(duration - .1, 13.)).save(args.output.with_suffix(".jpg"), quality=88)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for at in frames:
                    process.stdin.write(np.asarray(frame(float(at))).tobytes())
                process.stdin.close()
                if process.wait(timeout=60) != 0:
                    raise RuntimeError("Encoding failed")
            except BaseException:
                process.kill()
                process.wait()
                raise
    finally:
        for renderer in renderers:
            renderer.close()
    metadata = {"scope": __doc__, "case": str(args.case), "modes": args.modes,
                "frames": len(frames), "fps": fps, "duration_s": len(frames) / fps,
                "sha256": sha256(args.output), "bytes": args.output.stat().st_size,
                "script_sha256": sha256(__file__)}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
