"""Replay actual CPU frozen-teacher states and scores without resimulation."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.visualization import render_option


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--mode", choices=("mean", "sample"), default="mean")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = json.loads((args.case / "report.json").read_text())
    inputs = []
    for branch in ("original", "rim"):
        directory = args.case / args.mode / branch
        model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
        model.vis.global_.offwidth, model.vis.global_.offheight = 480, 340
        model.vis.headlight.ambient[:] = 0.4
        model.vis.map.znear = 0.002
        with np.load(directory / "trajectory.npz", allow_pickle=False) as a:
            motion = {k: a[k] for k in a.files}
        assert np.isfinite(motion["qpos"]).all() and np.all(np.diff(motion["time"]) > 0)
        result = json.loads((directory / "report.json").read_text())
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [0.12, 0.08, 0.92]
        camera.distance, camera.azimuth, camera.elevation = 1.2, 135, -27
        inputs.append((branch, model, mujoco.MjData(model), motion, result, camera))
    title, font, small = [
        ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", n)
        for n in (21, 17, 15)
    ]
    option = render_option()
    renderers = [mujoco.Renderer(x[1], height=340, width=480) for x in inputs]
    duration = max(float(x[3]["time"][-1]) for x in inputs)
    fps, width, height = 12, 960, 476
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def frame(at):
        canvas = Image.new("RGB", (width, height), "#111c2b")
        draw = ImageDraw.Draw(canvas)
        mode = "确定性输出" if args.mode == "mean" else "固定噪声采样"
        draw.text(
            (12, 6),
            f"冻结教师 u{report['checkpoint_progress']['iterations']} · "
            f"{args.case.name} · {mode} · {at:.2f}s",
            font=title,
            fill="white",
        )
        draw.text(
            (12, 38),
            "手指动作与score全部来自教师；原固定高目标与连续2秒成功判定",
            font=small,
            fill="#c4d3e7",
        )
        for slot, (branch, model, data, motion, result, camera) in enumerate(inputs):
            i = max(0, int(np.searchsorted(motion["time"], at, side="right") - 1))
            data.qpos[:], data.qvel[:] = motion["qpos"][i], motion["qvel"][i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            renderers[slot].update_scene(data, camera=camera, scene_option=option)
            x = slot * 480
            canvas.paste(Image.fromarray(renderers[slot].render().copy()), (x, 88))
            label = (
                "原接近"
                if branch == "original"
                else ("对照复跑（接近不变）" if report["candidate"] is None else "边缘接近候选")
            )
            draw.text((x + 12, 63), label, font=font, fill="white")
            engaged = "教师接管" if motion["engaged"][i] else "尚未接管"
            phase = "抬升" if motion["phase"][i] == "lift" else "接近"
            score = motion["action"][i, -1]
            draw.text(
                (x + 10, 431),
                f"score {score:.3f} · {engaged} · {phase}",
                font=small,
                fill="#c4d3e7",
            )
            distance = np.linalg.norm(motion["object"][i] - result["fixed_production_object_goal"])
            end = " · 回合结束，保持末帧" if at > motion["time"][-1] else ""
            draw.text(
                (x + 10, 452),
                f"距目标 {distance * 1000:.0f}mm · 当前保持 {motion['hold_time'][i]:.2f}s{end}",
                font=small,
                fill="#c4d3e7",
            )
        return canvas

    command = [
        str(repository_root() / ".venv/bin/ffmpeg"),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-crf",
        "25",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    try:
        frame(min(17.0, duration - 0.1)).save(args.output.with_suffix(".jpg"), quality=88)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for at in np.arange(0.0, duration, 1 / fps):
                    process.stdin.write(np.asarray(frame(float(at))).tobytes())
                process.stdin.close()
                if process.wait(timeout=60):
                    raise RuntimeError("Video encoding failed")
            except BaseException:
                process.kill()
                process.wait()
                raise
    finally:
        for renderer in renderers:
            renderer.close()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                case=str(args.case),
                mode=args.mode,
                checkpoint_sha256=report["checkpoint_sha256"],
                saved_states_replayed=True,
                dynamics_resimulated=False,
                duration_seconds=duration,
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
