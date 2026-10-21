"""Record real dynamics with overview and hand close-up; FFmpeg supplies labels."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from .env import BlindGraspEnv, TaskConfig, scripted_action


def record_video(output: Path, seconds=10.0, fps=30):
    if seconds <= 0 or fps < 1:
        raise ValueError("Positive duration and frame rate required")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install FFmpeg to encode the MP4 recording")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    env = BlindGraspEnv(config=TaskConfig(episode_seconds=seconds))
    env.model.vis.global_.offwidth = 640
    env.model.vis.global_.offheight = 480
    env.model.vis.headlight.ambient[:] = 0.5
    env.model.vis.headlight.diffuse[:] = 0.65
    overview, closeup = mujoco.MjvCamera(), mujoco.MjvCamera()
    overview.lookat[:] = [-0.25, 0.0, 0.42]
    overview.distance, overview.azimuth, overview.elevation = 1.7, 135, -25
    closeup.distance, closeup.azimuth, closeup.elevation = 0.42, 145, -20
    frames = 0
    trace = []
    max_speed = 0.0
    initial_palm = env.data.site_xpos[env.index.palm_site].copy()
    initial_object = env.data.xpos[env.index.object_body].copy()
    initial_wrists = env.data.qpos[env.index.palm_qpos[6:]].copy()
    max_palm_displacement = 0.0
    max_wrist_displacement = 0.0
    total_frames = int(np.ceil(seconds * fps))

    with tempfile.TemporaryDirectory(prefix="boya-video-") as temporary:
        temporary = Path(temporary)
        raw_video = temporary / "raw.mp4"
        with (temporary / "encoder.log").open("w+") as error_log:
            command = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x480",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(raw_video),
            ]
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_log)
            try:
                with mujoco.Renderer(env.model, height=480, width=640) as renderer:

                    def capture(current):
                        nonlocal frames, max_speed, max_palm_displacement, max_wrist_displacement
                        max_speed = max(max_speed, float(np.max(np.abs(current.data.qvel))))
                        if frames >= total_frames or current.data.time + 1e-9 < frames / fps:
                            return
                        # Refresh render kinematics after integration; no pose/state rewrites.
                        mujoco.mj_forward(current.model, current.data)
                        palm_position = current.data.site_xpos[current.index.palm_site]
                        closeup.lookat[:] = palm_position + [-0.045, 0, -0.025]
                        renderer.update_scene(current.data, camera=overview)
                        wide = renderer.render().copy()
                        renderer.update_scene(current.data, camera=closeup)
                        detail = renderer.render()
                        encoder.stdin.write(np.concatenate((wide, detail), axis=1).tobytes())
                        max_palm_displacement = max(
                            max_palm_displacement,
                            float(np.linalg.norm(palm_position - initial_palm)),
                        )
                        max_wrist_displacement = max(
                            max_wrist_displacement,
                            float(
                                np.max(
                                    np.abs(
                                        current.data.qpos[current.index.palm_qpos[6:]]
                                        - initial_wrists
                                    )
                                )
                            ),
                        )
                        trace.append(
                            {
                                "frame": frames,
                                "simulation_time": float(current.data.time),
                                "phase": current.fsm.phase.value,
                                "engaged": current.engaged,
                                "palm_position": palm_position.tolist(),
                                "wrist_positions": current.data.qpos[
                                    current.index.palm_qpos[6:]
                                ].tolist(),
                                "object_position": current.data.xpos[
                                    current.index.object_body
                                ].tolist(),
                            }
                        )
                        frames += 1

                    capture(env)
                    while env.elapsed < seconds:
                        # Demonstrate forward/backward FSM transitions, then finger opening.
                        score = 0.8 if 3 <= env.elapsed < 6 else 0.0
                        action = scripted_action(env, score=score)
                        if env.elapsed >= 8:
                            action[:16] = env.open_pose
                        env.step(action, observer=capture)
                encoder.stdin.close()
                status = encoder.wait(timeout=60)
                if status:
                    error_log.seek(0)
                    raise RuntimeError(f"FFmpeg encoding failed: {error_log.read()}")
            except BaseException:
                encoder.kill()
                encoder.wait()
                raise

        font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        labels = (
            "drawbox=x=0:y=0:w=iw:h=62:color=black@0.75:t=fill,"
            f"drawtext=fontfile={font}:text='UR16e + Boya V3.2 | Scripted diagnostic - untrained':"
            "fontcolor=white:fontsize=23:x=18:y=8,"
            f"drawtext=fontfile={font}:text='Overview':fontcolor=white:fontsize=18:x=18:y=38,"
            f"drawtext=fontfile={font}:text='Hand and wrist close-up':"
            "fontcolor=white:fontsize=18:x=658:y=38,"
            "drawbox=x=0:y=ih-34:w=iw:h=34:color=black@0.75:t=fill,"
            f"drawtext=fontfile={font}:"
            "text='Timed script - no learned grasp policy or grasp success':"
            "fontcolor=white:fontsize=19:x=18:y=h-26"
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_video),
                "-vf",
                labels,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )

    report = {
        "kind": "scripted_diagnostic_video",
        "trained_policy": False,
        "output": str(output),
        "frames": frames,
        "fps": fps,
        "video_seconds": frames / fps,
        "simulation_seconds": env.elapsed,
        "resolution": [1280, 480],
        "physics_dt": env.config.physics_dt,
        "policy_dt": env.config.policy_dt,
        "max_palm_displacement_m": max_palm_displacement,
        "max_wrist_displacement_rad": max_wrist_displacement,
        "max_abs_qvel": max_speed,
        "object_vertical_change_m": float(
            env.data.xpos[env.index.object_body, 2] - initial_object[2]
        ),
        "success": bool(env.success),
        "simulator_warning_count": sum(int(w.number) for w in env.data.warning),
        "protocol": "0-3s reach/close; 3-6s lift command; 6-8s return; 8s+ finger opening",
        "trace": trace,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return {key: value for key, value in report.items() if key != "trace"}
