"""Render a captured full-scale wrist event, without rerunning its dynamics."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.visualization import configure_camera, render_option


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.capture / "capture_report.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    config = json.loads((args.capture / "configuration.json").read_text())
    peak = report["peak"]
    with np.load(args.capture / "peak_world_motion.npz", allow_pickle=False) as saved:
        motion = {key: saved[key] for key in saved.files}
    bank = ObjectBank(
        protocol["data_root"], config,
        object_ids=[peak["object_id"]], scales=[peak["scale"]],
    )
    env = PaperTaskEnv(bank, evaluation=True)
    env.reset(variant=0, randomize=False)
    dt, peak_index = report["physics_dt"], report["peak_frame_index"]
    # Object geometry is constant in this clip. Refuse a reset into another asset.
    if np.any(motion["variant"] != peak["variant"]):
        raise ValueError("This renderer requires one object variant per clip")
    names = list(motion["names"])
    trace = motion["wrist"]
    peak_values = dict(zip(names, trace[peak_index, peak["axis"]].tolist()))
    if abs(peak_values["velocity_after"]) != peak["speed_rad_s"]:
        raise AssertionError("Video event metadata differs from recorded velocity")

    # Positions below are reconstructed from saved poses. Dynamic forces come
    # only from the original Warp trace, never from this CPU forward pass.
    palm_positions = []
    for qpos in motion["qpos"]:
        env.data.qpos[:] = qpos
        mujoco.mj_kinematics(env.model, env.data)
        palm_positions.append(env.data.site_xpos[env.index.palm_site].copy())
    palm_positions = np.asarray(palm_positions)
    palm_vz = np.gradient(palm_positions[:, 2], dt)
    before_index = max(0, peak_index - 1)
    env.data.qpos[:] = motion["qpos"][before_index]
    env.data.qvel[:] = motion["qvel"][before_index]
    mujoco.mj_forward(env.model, env.data)
    contacts = []
    for contact in env.data.contact:
        contacts.append({
            "geom1": env.model.geom(int(contact.geom1)).name,
            "geom2": env.model.geom(int(contact.geom2)).name,
            "body1": env.model.body(int(env.model.geom_bodyid[contact.geom1])).name,
            "body2": env.model.body(int(env.model.geom_bodyid[contact.geom2])).name,
            "distance_m": float(contact.dist),
        })
    over_speed = np.any(np.abs(motion["qvel"][:, env.index.palm_dofs[-2:]]) > 3.14, axis=1)
    edges = np.diff(np.r_[False, over_speed, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    event = {
        **report,
        "measured_peak_wrist_trace": peak_values,
        "palm_position_m": palm_positions[peak_index].tolist(),
        "palm_vertical_velocity_finite_difference_m_s": float(palm_vz[peak_index]),
        "palm_goal_m": motion["goal"][peak_index].tolist(),
        "contact_geometry_from_saved_preintegration_pose_cpu": contacts,
        "contact_geometry_note": "CPU geometry inspection, not original GPU forces",
        "selected_world_fraction_above_3p14": float(over_speed.mean()),
        "selected_world_longest_contiguous_above_3p14_s": float(lengths.max(initial=0) * dt),
        "selected_world_max_arm_command_error_rad": float(np.abs(
            motion["palm_command"][:, :6] - motion["qpos"][:, env.index.palm_qpos[:6]]
        ).max()),
    }
    (args.capture / "video_event.json").write_text(json.dumps(event, indent=2) + "\n")
    columns = np.column_stack((
        motion["time"], palm_positions, palm_vz, motion["goal"],
        motion["phase"], motion["action"][:, -1], trace.reshape(len(trace), -1),
    ))
    header = ["time_s", "palm_x", "palm_y", "palm_z", "palm_vz", "goal_x", "goal_y",
              "goal_z", "phase_lift", "score"]
    header += [f"{joint}_{name}" for joint in ("FAJ3", "FAJ1") for name in names]
    np.savetxt(args.capture / "video_trace.csv", columns, delimiter=",", header=",".join(header))

    ffmpeg = shutil.which("ffmpeg") or str(
        repository_root() / "downloads/tools/ffmpeg-reader/bin/ffmpeg"
    )
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font, small = ImageFont.truetype(font_path, 23), ImageFont.truetype(font_path, 21)
    overview, detail = mujoco.MjvCamera(), mujoco.MjvCamera()
    configure_camera(overview, env, "overview")
    overview.lookat[:] = [-0.05, 0.15, 0.92]
    overview.distance = 2.65
    option = render_option()
    video_metadata = []
    with mujoco.Renderer(env.model, height=540, width=720) as renderer:
        def frame(index, label):
            env.data.qpos[:] = motion["qpos"][index]
            env.data.qvel[:] = motion["qvel"][index]
            mujoco.mj_forward(env.model, env.data)
            configure_camera(detail, env, "hand")
            # Keep the table visible; a camera fixed on the peak helps expose
            # motion that a continuously tracking close-up can conceal.
            detail.lookat[:] = palm_positions[peak_index] + [0.025, 0, -0.045]
            detail.distance = 0.57
            renderer.update_scene(env.data, camera=overview, scene_option=option)
            scene = renderer.scene
            marker = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                marker, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.012),
                motion["goal"][index].astype(float), np.eye(3).ravel(),
                np.array([0.0, 0.8, 1.0, 0.8], dtype=np.float32),
            )
            scene.ngeom += 1
            wide = renderer.render().copy()
            renderer.update_scene(env.data, camera=detail, scene_option=option)
            close = renderer.render().copy()
            canvas = Image.new("RGB", (1440, 720), (20, 24, 30))
            canvas.paste(Image.fromarray(np.concatenate((wide, close), axis=1)), (0, 90))
            draw = ImageDraw.Draw(canvas)
            draw.text((14, 8),
                      f"{report['worlds']}-world YCB | {peak['object_id']} x{peak['scale']}"
                      f" | world {peak['world']}"
                      " | command_margin", font=font, fill="white")
            draw.text((14, 43),
                      f"{label} | t={motion['time'][index]:.3f}s | "
                      f"measured peak {peak['speed_rad_s']:.3f} rad/s at {peak['time_s']:.3f}s",
                      font=font, fill="#ffcc79")
            velocity = trace[index, :, names.index("velocity_after")]
            draw.text((14, 636),
                      f"Actual qdot: FAJ3 {velocity[0]:+.3f}, FAJ1 {velocity[1]:+.3f} rad/s"
                      f" | phase={'LIFT' if motion['phase'][index] else 'REACH'}"
                      f" | score={motion['action'][index, -1]:.3f}", font=small, fill="white")
            draw.text((14, 665),
                      f"Palm z={palm_positions[index, 2]:.3f}m, vz={palm_vz[index]:+.3f}m/s"
                      f" | target z={motion['goal'][index, 2]:.3f}m (cyan marker)"
                      " | unconverged PPO exploration", font=small, fill="#c6d3df")
            return canvas

        frame(peak_index, "EXACT PEAK FRAME - new capture").save(args.capture / "peak_frame.png")
        total = len(motion["qpos"])
        normal = np.minimum((np.arange(0, total * dt, 1 / 30) / dt).round().astype(int), total - 1)
        low, high = max(0, peak_index - 120), min(total - 1, peak_index + 120)
        # One recorded millisecond per frame: 30 fps gives exactly 1/33.33 speed.
        slow = np.arange(low, high + 1)
        for name, indices, label in (
            ("normal_speed.mp4", normal, "REAL TIME - recorded states"),
            ("peak_slow.mp4", slow, "SLOW MOTION 1/33.33x - one measured ms per frame"),
        ):
            path = args.capture / name
            command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format",
                       "rgb24", "-video_size", "1440x720", "-framerate", "30", "-i", "-",
                       "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            with path.with_suffix(".encoder.log").open("w") as log:
                encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
                try:
                    for index in indices:
                        encoder.stdin.write(np.asarray(frame(int(index), label)).tobytes())
                    encoder.stdin.close()
                    if encoder.wait(timeout=60):
                        raise RuntimeError(f"Encoding failed: {path}")
                except BaseException:
                    encoder.kill()
                    encoder.wait()
                    raise
            subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)
            video_metadata.append({"path": name, "frames": len(indices), "fps": 30,
                                   "sha256": sha256(path), "decode_check": "passed"})
            print(json.dumps(video_metadata[-1]), flush=True)
    (args.capture / "videos.json").write_text(json.dumps({
        "videos": video_metadata, "render_script_sha256": sha256(Path(__file__)),
        "saved_pose_rendering": True, "physics_resimulated": False,
    }, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low, high = max(0, peak_index - 120), min(total - 1, peak_index + 120)
    window = slice(low, high + 1)
    x = (np.arange(low, high + 1) - peak_index) * dt * 1000
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for axis, joint in enumerate(("FAJ3", "FAJ1")):
        axes[0].plot(x, trace[window, axis, names.index("velocity_after")], label=joint)
    axes[0].axhline(3.14, color="gray", linestyle="--", label="hardware description +/-3.14")
    axes[0].axhline(-3.14, color="gray", linestyle="--")
    axes[0].set_ylabel("Actual speed (rad/s)")
    axes[1].plot(x, palm_positions[window, 2], label="actual palm")
    axes[1].plot(x, motion["goal"][window, 2], label="palm goal")
    axes[1].set_ylabel("World z (m)")
    for key in ("actuator_torque", "contact_torque", "limit_torque", "equality_torque"):
        axes[2].plot(x, trace[window, peak["axis"], names.index(key)], label=key)
    axes[2].set_ylabel(f"{peak['joint']} torque (Nm)")
    axes[2].set_xlabel("Time relative to measured speed peak (ms)")
    for ax in axes:
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.2)
    fig.suptitle(f"New capture: world {peak['world']} / {peak['object_id']} / "
                 f"{peak['speed_rad_s']:.3f} rad/s")
    fig.tight_layout()
    fig.savefig(args.capture / "peak_trace.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
