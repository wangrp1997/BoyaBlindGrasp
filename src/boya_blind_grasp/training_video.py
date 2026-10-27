"""Render compact saved training clips in a separate process, without dynamics."""

import argparse
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from .training_dashboard import atomic_json, process_alive, read_json


def render_clip(run, directory):
    # Imported only by the renderer; the web server has no MuJoCo/CUDA dependency.
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from .datasets import sha256
    from .robot import repository_root
    from .task import ObjectBank
    from .visualization import render_option, set_recorded_object_geometry

    run, directory = Path(run), Path(directory)
    manifest = read_json(directory / "clip.json")
    diagnostic = manifest.get("source") == "paired_control_diagnostic"
    manifest.update(status="rendering", renderer_pid=os.getpid())
    atomic_json(directory / "clip.json", manifest)
    with np.load(directory / "motion.npz", allow_pickle=False) as saved:
        motion = {key: saved[key] for key in saved.files}
    times = motion["time"]
    if len(times) < 2 or not np.all(np.diff(times) > 0) or not np.isfinite(motion["qpos"]).all():
        raise ValueError("Expected finite measured states with strictly increasing clip time")
    selected = manifest["worlds"]
    if not 1 <= len(selected) <= 4:
        raise ValueError("Expected one to four selected worlds")
    variants = manifest["variants"]
    used = {int(value) for value in motion["variant_index"].ravel()}
    protocol = read_json(run / "protocol.json")
    config = read_json(run / "configuration.json")
    bank = ObjectBank(
        protocol["data_root"], config,
        object_ids=sorted({variants[v]["object_id"] for v in used}),
        scales=sorted({variants[v]["scale"] for v in used}),
    )
    mapped = {v: next(row for row in bank.variants
                      if row.object_id == variants[v]["object_id"]
                      and row.scale == variants[v]["scale"]) for v in used}
    model = bank.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 480, 300
    model.vis.headlight.ambient[:] = .4
    model.vis.map.znear = .002
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance, camera.azimuth, camera.elevation = .96, 135, -27
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title, font, small = [ImageFont.truetype(font_path, size) for size in (22, 17, 14)]
    columns, rows = min(2, len(selected)), (len(selected) + 1) // 2
    width, height = columns * 480, 72 + rows * 364 + 44
    fps = manifest["fps"]
    duration = float(times[-1])
    frame_times = np.arange(0, duration, 1 / fps)
    option = render_option()
    ffmpeg = repository_root() / ".venv/bin/ffmpeg"
    if not ffmpeg.exists():
        located = shutil.which("ffmpeg")
        if located is None:
            raise FileNotFoundError("ffmpeg is required to render a training clip")
        ffmpeg = Path(located)
    temporary = directory / "video.tmp.mp4"
    command = [str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-threads", "2", "-crf", "25",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    with mujoco.Renderer(model, height=300, width=480) as renderer:
        def frame(at):
            index = max(0, int(np.searchsorted(times, at, side="right") - 1))
            canvas = Image.new("RGB", (width, height), "#101827")
            draw = ImageDraw.Draw(canvas)
            heading = "控制对照（非训练）" if diagnostic else "真实训练片段"
            draw.text((14, 5), "Boya Blind Grasp · " + heading, font=title, fill="#eef4ff")
            updates = int(motion["completed_updates"][index, 0])
            subtitle = (f"同初始状态、同手指指令 · 原速 {at:.2f}s" if diagnostic else
                        f"已完成更新 {updates} · 原速 {at:.2f}s · 保留训练随机扰动")
            draw.text((14, 39), subtitle, font=font, fill="#adc0d8")
            for slot, world in enumerate(selected):
                x, y = (slot % columns) * 480, 72 + (slot // columns) * 364
                variant = int(motion["variant_index"][index, slot])
                row = mapped[variant]
                set_recorded_object_geometry(model, bank.object_geoms, row)
                data.qpos[:] = motion["qpos"][index, slot]
                data.qvel[:] = motion["qvel"][index, slot]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                # Keep the same table view through resets, including slips and failures.
                camera.lookat[:] = [config["task"]["spawn_xy"][0] - .025,
                                    config["task"]["spawn_xy"][1], .84]
                renderer.update_scene(data, camera=camera, scene_option=option)
                canvas.paste(Image.fromarray(renderer.render().copy()), (x, y + 28))
                draw.text((x + 10, y + 3), f"{row.object_id} ×{row.scale:g}  |  world {world}",
                          font=small, fill="#edf3ff")
                elapsed = float(motion["elapsed"][index, slot])
                phase = "抬起" if motion["phase"][index, slot] else "接近"
                if "recovery_stage" in motion:
                    stage = int(motion["recovery_stage"][index, slot])
                    labels = ("自由接近", "接触锁定", "退让", "重新对准", "停止重试")
                    phase += " · " + (labels[stage] if 0 <= stage < len(labels) else "直接追踪")
                engage = "策略接管" if motion["engaged"][index, slot] else "预张手"
                z = data.qpos[bank.index.object_qpos + 2] - motion["rest_height"][index, slot]
                draw.text((x + 10, y + 334), f"回合 {elapsed:.2f}s · {phase} · {engage}"
                          f" · 高度 {z * 1000:+.0f}mm", font=small, fill="#c1d0e5")
                keys = ("active_goal", "object_estimate", "action_score")
                if all(key in motion for key in keys):
                    error = np.linalg.norm(data.site_xpos[bank.index.palm_site]
                                           - motion["active_goal"][index, slot]) * 1000
                    estimate_error = np.linalg.norm(data.xpos[bank.index.object_body]
                                                    - motion["object_estimate"][index, slot]) * 1000
                    score = motion["action_score"][index, slot]
                    score_text = f"score {score:.2f}" if np.isfinite(score) else "score 未记录"
                    draw.text((x + 10, y + 350),
                              f"{score_text} · 掌心目标误差 {error:.0f}mm"
                              f" · 物体估计误差 {estimate_error:.0f}mm",
                              font=small, fill="#c1d0e5")
            draw.text((14, height - 35), "实测姿态重绘；未重跑物理。复位处直接切换，无插值。",
                      font=small, fill="#93a9c4")
            return canvas

        frame(min(duration * .6, 6.)).save(directory / "preview.jpg", quality=84)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for at in frame_times:
                    encoder.stdin.write(np.asarray(frame(float(at))).tobytes())
                encoder.stdin.close()
                if encoder.wait(timeout=60) != 0:
                    raise RuntimeError("Training video encoding failed")
            except BaseException:
                encoder.kill()
                encoder.wait()
                raise
    temporary.replace(directory / "video.mp4")
    manifest.update(
        status="ready", rendered_unix_s=time.time(), frames_rendered=len(frame_times),
        video_duration_s=len(frame_times) / fps, bytes=(directory / "video.mp4").stat().st_size,
        video_sha256=sha256(directory / "video.mp4"), rendering="saved_pose_no_dynamics",
        reset_cuts=int((np.diff(motion["elapsed"], axis=0) < 0).sum()),
    )
    atomic_json(directory / "clip.json", manifest)
    return manifest


def prune_clips(root, keep):
    completed = [path for path in sorted(Path(root).glob("*/clip.json"))
                 if read_json(path, {}).get("status") in ("ready", "error")]
    for path in completed[:-keep]:
        shutil.rmtree(path.parent)


def worker(run, parent_pid, keep):
    run = Path(run)
    root = run / "monitor/clips"
    while True:
        queue = [path for path in sorted(root.glob("*/clip.json"))
                 if read_json(path, {}).get("status") == "captured"]
        if queue:
            directory = queue[0].parent
            try:
                render_clip(run, directory)
            except Exception as error:
                manifest = read_json(directory / "clip.json", {})
                manifest.update(status="error", error=str(error), traceback=traceback.format_exc())
                atomic_json(directory / "clip.json", manifest)
                traceback.print_exc()
            prune_clips(root, keep)
        elif not process_alive(parent_pid):
            break
        else:
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("worker", "render"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--keep", type=int, default=8)
    args = parser.parse_args()
    if args.kind == "worker":
        if args.parent_pid is None or args.keep < 1:
            parser.error("Worker needs a parent PID and a positive retention count")
        worker(args.run, args.parent_pid, args.keep)
    else:
        if args.clip is None:
            parser.error("Render needs --clip")
        render_clip(args.run, args.clip)


if __name__ == "__main__":
    main()
