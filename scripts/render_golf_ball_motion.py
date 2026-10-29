"""Render measured single-ball probe poses without rerunning dynamics."""

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from boya_blind_grasp.task import ObjectBank  # noqa: E402
from boya_blind_grasp.visualization import render_option  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    run = args.run
    config = json.loads((run / "configuration.json").read_text())
    report = json.loads((run / "report.json").read_text())
    names = ["far_off", "approach_off", "far_on", "approach_on"]
    labels = [
        "手保持远离 · 关闭扰动",
        "手正常接近 · 关闭扰动",
        "手保持远离 · 原训练扰动",
        "手正常接近 · 原训练扰动",
    ]
    motion, boundaries = {}, {}
    for name in names:
        with np.load(run / f"{name}.npz", allow_pickle=False) as data:
            motion[name] = {key: data[key].copy() for key in data.files}
        boundaries[name] = json.loads((run / f"{name}_boundaries.json").read_text())
    bank = ObjectBank(args.data_root, config, object_ids=["058_golf_ball"], scales=[1.2])
    model = bank.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 480, 300
    model.vis.headlight.ambient[:] = 0.4
    model.vis.map.znear = 0.002
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance, camera.azimuth, camera.elevation = 0.90, 135, -30
    camera.lookat[:] = [0.25, 0.15, 0.77]
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fonts = [ImageFont.truetype(font_path, size) for size in [21, 16, 14]]
    width, height, fps = 960, 840, 24
    duration = min(float(motion[name]["time"][-1]) for name in names)
    initial = motion[names[0]]["qpos"][0, bank.index.object_qpos : bank.index.object_qpos + 2]
    option = render_option()
    ffmpeg = Path(__file__).resolve().parents[1] / ".venv/bin/ffmpeg"
    command = [
        str(ffmpeg),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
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
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(run / "comparison.mp4"),
    ]
    preview_time = min(duration * 0.6, 6.0)
    preview_saved = False
    with mujoco.Renderer(model, height=300, width=480) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for at in np.arange(0, duration, 1 / fps):
                canvas = Image.new("RGB", (width, height), "#101929")
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (12, 8),
                    "高尔夫球独立对照 · 同完整初态/RNG · 原物理",
                    font=fonts[0],
                    fill="#eef4ff",
                )
                draw.text(
                    (12, 39),
                    f"实际记录姿态重绘，无动力学重跑 · t={at:.2f}s · 尺度1.2",
                    font=fonts[1],
                    fill="#b9ccdf",
                )
                for slot, (name, label) in enumerate(zip(names, labels, strict=True)):
                    item = motion[name]
                    i = min(int(np.searchsorted(item["time"], at)), len(item["time"]) - 1)
                    data.qpos[:] = item["qpos"][i]
                    data.qvel[:] = item["qvel"][i]
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    x, y = (slot % 2) * 480, 70 + (slot // 2) * 368
                    canvas.paste(Image.fromarray(renderer.render().copy()), (x, y + 27))
                    draw.text((x + 8, y + 3), label, font=fonts[1], fill="#eef4ff")
                    xy = item["qpos"][i, bank.index.object_qpos : bank.index.object_qpos + 2]
                    drift = np.linalg.norm(xy - initial) * 1000
                    force = item["force"][i, 0]
                    contacts = int(item["count"][i, 0])
                    draw.text(
                        (x + 8, y + 329),
                        f"球平移 {drift:.1f}mm · 手球接触 {contacts} · 法向力 {force:.3f}N",
                        font=fonts[2],
                        fill="#c1d5e8",
                    )
                    events = [e for e in report["branches"][name]["kicks"] if e["time_s"] <= at]
                    message = "本回合未注入速度扰动"
                    if events:
                        e = events[-1]
                        speed = np.linalg.norm(e["delta_velocity_m_s"])
                        message = f"最近扰动 t={e['time_s']:.3f}s · Δv={speed:.3f}m/s"
                    draw.text((x + 8, y + 348), message, font=fonts[2], fill="#f6d37c")
                draw.text(
                    (12, 813),
                    "固定张手目标/score0；独立物理测试，不是已学策略的抓取评估。",
                    font=fonts[2],
                    fill="#9fb1c8",
                )
                encoder.stdin.write(np.asarray(canvas).tobytes())
                if not preview_saved and at >= preview_time:
                    canvas.save(run / "comparison.jpg", quality=90)
                    preview_saved = True
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed")
    print(
        json.dumps(
            {
                "video": str(run / "comparison.mp4"),
                "duration_s": duration,
                "rendering": "recorded poses only, no dynamics",
            }
        )
    )


if __name__ == "__main__":
    main()
