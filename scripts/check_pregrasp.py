"""Reproducible CPU pregrasp/closure diagnostic, never a learned-policy evaluation."""

import argparse
import json
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config
from boya_blind_grasp.visualization import configure_camera, render_option, write_png


def rotation_error_deg(actual, target):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (target @ actual.T).ravel())
    return float(np.rad2deg(2 * np.arctan2(np.linalg.norm(quat[1:]), abs(quat[0]))))


def run_case(env, variant, seconds, closing_pose=None, close_at=None, lift_at=None, observer=None):
    """Use the ordinary task step; never move/weld the object or bypass rate limits."""
    env.reset(variant=variant, randomize=False)
    initial_object = env.data.xpos[env.index.object_body].copy()
    wrist_low, wrist_high = np.full(2, np.inf), np.full(2, -np.inf)
    penetration = {"robot_table": 0.0, "robot_self": 0.0, "robot_object": 0.0}
    first_engaged, failure = None, None
    worst_robot_contact = {}
    first_object_contact = None
    trace = []
    max_displacement, peak_height, peak_coverage = 0.0, 0.0, 0.0
    max_wrist_violation = 0.0

    def sample(current):
        nonlocal first_engaged, max_displacement, peak_height, max_wrist_violation
        nonlocal first_object_contact
        wrist = current.data.qpos[current.index.palm_qpos[-2:]]
        np.minimum(wrist_low, wrist, out=wrist_low)
        np.maximum(wrist_high, wrist, out=wrist_high)
        bounds = current.palm.limits[-2:]
        max_wrist_violation = max(
            max_wrist_violation, float(np.maximum(bounds[:, 0] - wrist, wrist - bounds[:, 1]).max())
        )
        position = current.data.qpos[current.index.object_qpos : current.index.object_qpos + 3]
        max_displacement = max(max_displacement, float(np.linalg.norm(position - initial_object)))
        peak_height = max(peak_height, float(position[2] - initial_object[2]))
        if current.engaged and first_engaged is None:
            first_engaged = {
                "time": float(current.data.time),
                "palm_target_error_m": float(
                    np.linalg.norm(
                        current.data.site_xpos[current.index.palm_site] - current.reach_position
                    )
                ),
            }
        for contact in current.data.contact:
            if contact.dist >= 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            ba, bb = current.model.geom_bodyid[[a, b]]
            if current.index.object_body in (ba, bb):
                if ba and bb:
                    if first_object_contact is None:
                        first_object_contact = {
                            "time": float(current.data.time),
                            "engaged": bool(current.engaged),
                            "palm_object_distance_m": float(
                                np.linalg.norm(
                                    current.data.site_xpos[current.index.palm_site]
                                    - current.object_estimate
                                )
                            ),
                            "bodies": [
                                current.model.body(int(ba)).name,
                                current.model.body(int(bb)).name,
                            ],
                        }
                    penetration["robot_object"] = max(
                        penetration["robot_object"], -float(contact.dist)
                    )
            elif ba and bb:
                if -float(contact.dist) > penetration["robot_self"]:
                    worst_robot_contact.update(
                        bodies=[current.model.body(int(ba)).name, current.model.body(int(bb)).name],
                        time=float(current.data.time),
                    )
                penetration["robot_self"] = max(penetration["robot_self"], -float(contact.dist))
            elif current.model.geom(a).name == "table" or current.model.geom(b).name == "table":
                penetration["robot_table"] = max(penetration["robot_table"], -float(contact.dist))
        if observer is not None:
            observer(current)

    sample(env)
    try:
        while env.elapsed < seconds:
            closing = close_at is not None and env.elapsed >= close_at
            fingers = closing_pose if closing else env.open_pose
            score = float(lift_at is not None and env.elapsed >= lift_at)
            _, _, _, _, info = env.step(np.r_[fingers, score], observer=sample)
            peak_coverage = max(peak_coverage, info["reward_terms"]["coverage"])
            palm = env.data.site_xpos[env.index.palm_site]
            rotation = env.data.site_xmat[env.index.palm_site].reshape(3, 3)
            object_position = env.data.xpos[env.index.object_body]
            _, inner = env.surfaces.contacts(env.model, env.data, env.index)
            inner_names = [
                env.model.body(body).name
                for body, active in zip(env.index.contact_bodies, inner, strict=True)
                if active
            ]
            trace.append(
                {
                    "time": env.elapsed,
                    "phase": env.fsm.phase.value,
                    "reach_position_error_m": float(np.linalg.norm(palm - env.reach_position)),
                    "orientation_error_deg": rotation_error_deg(rotation, env.reach_rotation),
                    "object_position": object_position.tolist(),
                    "object_in_palm": (rotation.T @ (object_position - palm)).tolist(),
                    "inner_coverage": info["reward_terms"]["coverage"],
                    "inner_links": inner_names,
                    "finger_positions": env.data.qpos[env.index.finger_qpos].tolist(),
                    "finger_commands": env.finger_target.q.tolist(),
                    "success": info["success"],
                }
            )
    except FloatingPointError as error:
        failure = str(error)
    return {
        "object": env.variant.object_id,
        "scale": env.variant.scale,
        "seconds": env.elapsed,
        "trained_policy": False,
        "failure": failure,
        "initial_object": initial_object.tolist(),
        "first_engaged": first_engaged,
        "first_robot_object_contact": first_object_contact,
        "max_penetration_m": penetration,
        "worst_self_contact": worst_robot_contact,
        "wrist_min_deg": np.rad2deg(wrist_low).tolist(),
        "wrist_max_deg": np.rad2deg(wrist_high).tolist(),
        "max_wrist_violation_deg": float(np.rad2deg(max_wrist_violation)),
        "max_object_displacement_m": max_displacement,
        "peak_object_lift_m": peak_height,
        "peak_inner_coverage": peak_coverage,
        "object_goal_error_m": float(
            np.linalg.norm(env.data.xpos[env.index.object_body] - env.goal)
        ),
        "hold_seconds": env.hold_time,
        "scripted_task_success": env.success,
        "warnings": sum(int(w.number) for w in env.data.warning),
        "trace": trace,
    }


@contextmanager
def diagnostic_video(env, output, seconds):
    """Render without refreshing physics, so recording cannot change the trajectory."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        fallback = repository_root() / "downloads/tools/ffmpeg-reader/bin/ffmpeg"
        if not fallback.is_file():
            raise RuntimeError("FFmpeg is required for --video")
        ffmpeg = str(fallback)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames, total_frames = 0, int(np.ceil(seconds * 30))
    caption = (
        "drawbox=x=0:y=0:w=iw:h=38:color=black@0.7:t=fill,"
        "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
        "text='UR16e + Boya - scripted pregrasp diagnostic - no learned policy':"
        "fontcolor=white:fontsize=20:x=12:y=9"
    )
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1440x540",
        "-framerate",
        "30",
        "-i",
        "-",
        "-an",
        "-vf",
        caption,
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
    ]
    with output.with_suffix(".encoder.log").open("w+") as log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            with mujoco.Renderer(env.model, height=540, width=720) as renderer:
                overview, detail = mujoco.MjvCamera(), mujoco.MjvCamera()
                configure_camera(overview, env, "overview")
                overview.lookat[:] = [-0.05, 0.15, 0.92]
                overview.distance = 2.65
                option = render_option()

                def capture(current):
                    nonlocal frames
                    if frames >= total_frames or current.data.time + 1e-9 < frames / 30:
                        return
                    configure_camera(detail, current, "hand")
                    detail.distance = 0.55
                    renderer.update_scene(current.data, camera=overview, scene_option=option)
                    wide = renderer.render().copy()
                    renderer.update_scene(current.data, camera=detail, scene_option=option)
                    picture = np.concatenate((wide, renderer.render()), axis=1)
                    encoder.stdin.write(picture.tobytes())
                    if frames == total_frames - 1:
                        write_png(output.with_suffix(".png"), picture)
                    frames += 1

                yield capture
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                log.seek(0)
                raise RuntimeError(f"FFmpeg encoding failed: {log.read()}")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise
    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
    output.with_suffix(".video.json").write_text(
        json.dumps(
            {
                "kind": "scripted_pregrasp_diagnostic",
                "trained_policy": False,
                "frames": frames,
                "fps": 30,
                "sha256": sha256(output),
                "decode_verified": True,
                "kinematics": "render uses existing transforms; no forward pass or state updates",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--objects",
        nargs="+",
        default=["013_apple", "005_tomato_soup_can", "025_mug", "006_mustard_bottle"],
    )
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--closing-pose", type=Path)
    parser.add_argument("--close-at", type=float)
    parser.add_argument("--lift-at", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if not 0 < args.seconds <= config["task"]["evaluation_seconds"]:
        parser.error("Duration must be positive and within the evaluation horizon")
    if (args.closing_pose is None) != (args.close_at is None):
        parser.error("--closing-pose and --close-at must be specified together")
    if args.close_at is not None and not 0 <= args.close_at < args.seconds:
        parser.error("Closure must start within the diagnostic")
    if args.lift_at is not None and (
        args.close_at is None or not args.close_at <= args.lift_at < args.seconds
    ):
        parser.error("Lift must follow closure and start within the diagnostic")
    bank = ObjectBank(args.data_root, config, object_ids=args.objects, scales=args.scales)
    if args.video is not None and len(bank.variants) != 1:
        parser.error("--video requires exactly one object and one scale")
    env = PaperTaskEnv(bank, evaluation=True)
    closing_pose, closing_source = None, None
    if args.closing_pose:
        closing_source = json.loads(args.closing_pose.read_text())
        targets = closing_source["targets"]
        if set(targets) != set(FINGER_JOINTS):
            parser.error("Closing pose must specify the 16 named finger joints")
        closing_pose = np.array([targets[name] for name in FINGER_JOINTS], dtype=float)
        if (
            not np.isfinite(closing_pose).all()
            or np.any(closing_pose < env.index.finger_limits[:, 0])
            or np.any(closing_pose > env.index.finger_limits[:, 1])
        ):
            parser.error("Closing pose must be finite and within finger limits")
    report = {
        "kind": "scripted_pregrasp_feasibility_diagnostic",
        "trained_policy": False,
        "original_paper_environment": False,
        "configuration": config,
        "assets": bank.metadata,
        "closing_pose": closing_source,
        "close_at": args.close_at,
        "lift_at": args.lift_at,
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for variant in range(len(bank.variants)):
        recording = (
            diagnostic_video(env, args.video, args.seconds) if args.video else nullcontext(None)
        )
        with recording as observer:
            result = run_case(
                env, variant, args.seconds, closing_pose, args.close_at, args.lift_at, observer
            )
        report["cases"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "trace"}), flush=True)
    if any(case["failure"] for case in report["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
