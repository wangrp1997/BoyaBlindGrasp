"""Render measured states from record_training_demo; never rerun dynamics."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.visualization import render_option, set_recorded_object_geometry

LABELS = {"004_sugar_box": "糖盒", "013_apple": "苹果", "025_mug": "杯子",
          "072-b_toy_airplane": "飞机 B（机翼部件）"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--video-stem", default="training_demo")
    args = parser.parse_args()
    capture = json.loads((args.capture / "demo_capture.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    config = json.loads((args.capture / "configuration.json").read_text())
    selected = capture["selected_worlds"]
    if len(selected) != 4:
        raise ValueError("The four-view renderer requires four selected worlds")
    motions = []
    for row in selected:
        with np.load(args.capture / f"world_{row['world']}_motion.npz") as saved:
            motion = {key: saved[key] for key in saved.files}
        if not len(motion["time"]) or np.any(motion["variant"] != row["variant"]):
            raise ValueError("Expected a continuous single-object episode per selected world")
        for key in ("qpos", "qvel"):
            motion[key] = np.concatenate((motion["initial_" + key][None], motion[key]))
        for key in ("action", "phase", "goal", "engaged", "success", "disturbance_delta_v",
                    "completed_updates", "rejected"):
            initial = np.zeros_like(motion[key][0]) if key in (
                "phase", "engaged", "success", "disturbance_delta_v", "rejected"
            ) else motion[key][0]
            motion[key] = np.concatenate((np.asarray(initial)[None], motion[key]))
        motion["time"] = np.r_[0., motion["time"]]
        if not np.isfinite(motion["qpos"]).all() or not np.all(np.diff(motion["time"]) > 0):
            raise ValueError("Invalid measured trajectory")
        motions.append(motion)
    bank = ObjectBank(protocol["data_root"], config,
                      object_ids=[row["object_id"] for row in selected], scales=[1.0])
    model = bank.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 720, 405
    model.vis.headlight.ambient[:] = .4
    model.vis.map.znear = .002
    datas = [mujoco.MjData(model) for _ in selected]
    variants = [next(v for v in bank.variants if v.object_id == row["object_id"])
                for row in selected]
    table = model.geom("table").id
    center, halfwidth = model.geom_pos[table, :2], model.geom_size[table, :2]
    cameras = []
    for motion in motions:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = motion["initial_qpos"][bank.index.object_qpos:][:3] + [-.025, 0, .12]
        camera.distance, camera.azimuth, camera.elevation = .96, 135, -27
        cameras.append(camera)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title_font = ImageFont.truetype(font_path, 27)
    font, small = ImageFont.truetype(font_path, 21), ImageFont.truetype(font_path, 18)
    option = render_option()
    duration = min(float(motion["time"][-1]) for motion in motions)
    fps = 30
    frame_times = np.arange(0, duration + 1e-8, 1 / fps)
    summary = []
    for row, motion in zip(selected, motions, strict=True):
        qpos, qvel = motion["qpos"], motion["qvel"]
        z = qpos[:, bank.index.object_qpos + 2]
        xy = qpos[:, bank.index.object_qpos:bank.index.object_qpos + 2]
        outside = (np.abs(xy - center) > halfwidth).any(axis=1)
        delta = np.linalg.norm(
            motion["disturbance_delta_v"][1::config["task"]["policy_steps"]], axis=1
        )
        summary.append({**row,
                        "maximum_height_above_rest_mm": float(
                            (z - motion["rest_height"]).max()*1000),
                        "maximum_wrist_speed_rad_s": float(
                            np.abs(qvel[:, bank.index.palm_dofs[-2:]]).max()),
                        "training_velocity_disturbance_events": int((delta > 1e-6).sum()),
                        "first_center_outside_table_s": (
                            float(motion["time"][np.flatnonzero(outside)[0]])
                            if outside.any() else None),
                        "success_seen": bool(motion["success"].any()),
                        "duration_s": float(motion["time"][-1])})
    with mujoco.Renderer(model, height=405, width=720) as renderer:
        def frame(at):
            canvas = Image.new("RGB", (1440, 1120), "#141c27")
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 8), f"GPU 0 教师 PPO 训练  |  {capture['worlds']} 并行环境"
                      f" / {capture['variants']} 物体尺度变体", font=title_font, fill="white")
            draw.text((20, 48), f"训练初期随机探索 · 原速 · 仿真时间 {at:.3f} s"
                      f" · 录制样本在训练前选定", font=font, fill="#bfcede")
            for number, (row, motion, data, variant, camera) in enumerate(
                zip(selected, motions, datas, variants, cameras, strict=True)
            ):
                index = max(0, int(np.searchsorted(motion["time"], at, side="right") - 1))
                x, y = (number % 2) * 720, 90 + (number // 2) * 480
                set_recorded_object_geometry(model, bank.object_geoms, variant)
                data.qpos[:], data.qvel[:] = motion["qpos"][index], motion["qvel"][index]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                canvas.paste(Image.fromarray(renderer.render().copy()), (x, y + 34))
                label = LABELS.get(row["object_id"], row["object_id"])
                draw.text((x + 15, y), f"{label} ×1  | world {row['world']}"
                          f"  | 已完成更新 {motion['completed_updates'][index]}",
                          font=font, fill="white")
                phase = "抬起指令" if motion["phase"][index] else "接近指令"
                engage = "已接管手指" if motion["engaged"][index] else "保持预张手"
                z = motion["qpos"][index, bank.index.object_qpos + 2]
                draw.text((x + 15, y + 440), f"{phase} · {engage} · "
                          f"score {motion['action'][index, -1]:.2f} · "
                          f"物体升高 {(z - motion['rest_height'])*1000:.1f} mm",
                          font=small, fill="#c4d7e5")
                disturbance = float(np.linalg.norm(motion["disturbance_delta_v"][index]))
                if disturbance > 1e-6:
                    text = f"训练速度扰动 Δv={disturbance:.3f} m/s"
                    width = draw.textbbox((0, 0), text, font=small)[2] + 20
                    draw.rectangle((x + 12, y + 45, x + width, y + 78), fill="#593c15")
                    draw.text((x + 20, y + 47), text, font=small, fill="#ffce83")
                xy = motion["qpos"][index, bank.index.object_qpos:bank.index.object_qpos + 2]
                if (np.abs(xy - center) > halfwidth).any():
                    draw.rectangle((x + 12, y + 84, x + 305, y + 117), fill="#663332")
                    draw.text((x + 20, y + 86), "物体已越过桌边", font=small, fill="#ffd4ce")
            draw.text((20, 1060), "手指和 score 来自 PPO 策略采样；保留训练随机扰动。"
                      "机器人与物体均为逐毫秒实测状态重绘。", font=small, fill="#bfcede")
            draw.text((20, 1088), "仿真时间原速播放，省略网络更新等待；"
                      "这是训练初期，抓取表现尚未收敛。",
                      font=small, fill="#ffce83")
            return canvas

        for value in (0., min(2., duration), min(4., duration), min(8., duration)):
            frame(value).save(args.capture / f"{args.video_stem}_t{value:.1f}.png")
        frame(min(4., duration)).save(args.capture / f"{args.video_stem}_preview.png")
        if not args.preview_only:
            ffmpeg = repository_root() / ".venv/bin/ffmpeg"
            video = args.capture / f"{args.video_stem}.mp4"
            command = [str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-pixel_format", "rgb24", "-video_size", "1440x1120", "-framerate", str(fps),
                       "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for at in frame_times:
                    encoder.stdin.write(np.asarray(frame(float(at))).tobytes())
                encoder.stdin.close()
                if encoder.wait(timeout=60):
                    raise RuntimeError("Demo encoding failed")
            subprocess.run([str(ffmpeg), "-v", "error", "-i", str(video),
                            "-f", "null", "-"], check=True)
    report = {"capture": str(args.capture), "fps": fps, "frames": len(frame_times),
              "recorded_duration_s": duration, "selected_worlds": summary,
              "saved_pose_rendering": True, "dynamics_resimulated": False,
              "training_progress": capture["training_progress"], "failure": capture["failure"],
              "geometry_frame_mode": "explicit geom composition; stale sameframe hint disabled",
              "script_sha256": sha256(Path(__file__))}
    (args.capture / f"{args.video_stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
