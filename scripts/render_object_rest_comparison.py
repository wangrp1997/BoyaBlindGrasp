"""Compare saved free object motion with identical initial states and assets.

This only renders measured poses. It does not run dynamics or prescribe motion
to a physical simulation. The displayed grid and paths are visual overlays.
"""

import argparse
import copy
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.visualization import render_option


def position_metrics(states, start):
    values = states[start:].astype(np.float64)
    distances = np.linalg.norm(values[:, :3] - values[0, :3], axis=1) * 1000
    quats = values[:, 3:7]
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    angles = np.rad2deg(2 * np.arccos(np.clip(np.abs(quats @ quats[0]), 0, 1)))
    return {"max_position_mm": float(distances.max()),
            "net_position_mm": float(distances[-1]),
            "max_rotation_deg": float(angles.max())}


def line(scene, begin, end, rgba, width=1.):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                       np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width,
                         np.asarray(begin, dtype=np.float64), np.asarray(end, dtype=np.float64))
    scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = (args.before, args.after)
    reports = [json.loads((path / "report.json").read_text()) for path in runs]
    configs = [json.loads((path / "configuration.json").read_text()) for path in runs]
    modes = [config["simulation"].get("warp_collision_kernel", "legacy") for config in configs]
    stripped = copy.deepcopy(configs)
    for config in stripped:
        config["simulation"].pop("warp_collision_kernel", None)
    if stripped[0] != stripped[1] or modes != ["legacy", "support_v1"]:
        raise ValueError("Expected identical configurations except legacy -> support_v1")
    rows = [next(row for row in report["per_world"] if row["world"] == args.world)
            for report in reports]
    identities = [(row["object_id"], row["scale"]) for row in rows]
    if identities[0] != identities[1]:
        raise ValueError("Selected worlds refer to different objects")
    dt = reports[0]["physics_dt"]
    if dt != reports[1]["physics_dt"] or reports[0]["seed"] != reports[1]["seed"]:
        raise ValueError("Sources must use the same timestep and seed")
    states = [np.array(np.load(path / "object_motion_1ms.npy", mmap_mode="r")[:, args.world])
              for path in runs]
    if states[0].shape != states[1].shape:
        raise ValueError("Trajectories must cover the same measurement interval")
    np.testing.assert_array_equal(states[0][0], states[1][0])
    contacts = [np.array(np.load(path / "contact_counts_1ms.npy", mmap_mode="r")[:, args.world])
                for path in runs]
    if any(np.any(values[:, 1:] > 0) for values in contacts):
        raise ValueError("This comparison requires no robot or other-world object contacts")
    duration = (len(states[0]) - 1) * dt
    metrics = [{"full": position_metrics(values, 0),
                "last_second": position_metrics(values, max(0, len(values) - 1 - round(1 / dt)))}
               for values in states]
    object_id, scale = identities[0]
    bank = ObjectBank(args.data_root, configs[0], object_ids=[object_id], scales=[scale])
    model, index = bank.model, bank.index
    data = mujoco.MjData(model)
    # Hide the unrecorded robot in this rendering. Object/table geometry comes
    # from the audited task model, including the original object texture.
    table = model.geom("table").id
    visual = model.geom("object_visual").id
    model.geom_group[:] = 5
    model.geom_group[table], model.geom_group[visual] = 0, 1
    model.vis.global_.offwidth, model.vis.global_.offheight = 720, 450
    model.vis.headlight.ambient[:] = .45
    model.vis.headlight.diffuse[:] = .65
    model.vis.map.znear = .002
    model.geom_rgba[table] = [.77, .81, .85, 1]
    origin = states[0][0, :3].astype(np.float64)
    tabletop = model.geom_pos[table, 2] + model.geom_size[table, 2]
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = origin + [-.012, 0, -.003]
    camera.distance, camera.azimuth, camera.elevation = .36, 90, -64
    option = render_option()
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title_font = ImageFont.truetype(font_path, 29)
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 18)
    colors = ["#ec8a7b", "#70d9c1"]
    trajectory_colors = [[.92, .20, .12, 1], [.05, .6, .35, 1]]
    distances = [np.linalg.norm(values[:, :3].astype(float) - origin, axis=1) * 1000
                 for values in states]
    max_plot = float(max(10, np.ceil(max(values.max() for values in distances) / 10) * 10))
    fps = 30
    indices = np.unique(np.rint(np.linspace(0, len(states[0]) - 1,
                                          round(duration * fps) + 1)).astype(int))

    with mujoco.Renderer(model, height=450, width=720) as renderer:
        def frame(at):
            canvas = Image.new("RGB", (1440, 860), "#141c27")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 10), "玩具飞机 B（机翼部件）：相同初态，碰撞修复前后",
                      font=title_font, fill="white")
            draw.text((22, 53), f"{object_id}  |  尺度 {scale:g}  |  world {args.world}  |  "
                      f"真实时间 {at * dt:.3f} / {duration:.3f} s", font=font, fill="#c3cfdf")
            for side in range(2):
                x = side * 720
                draw.text((x + 22, 94), ("修复前 · legacy" if side == 0
                                        else "修复后 · support_v1"),
                          font=font, fill=colors[side])
                draw.text((x + 350, 94), f"离初始位置 {distances[side][at]:.3f} mm",
                          font=font, fill="white")
                data.qpos[index.object_qpos:index.object_qpos + 7] = states[side][at, :7]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                z = tabletop + .00015
                for offset in np.arange(-.15, .151, .01):
                    shade = [.18, .23, .30, .6]
                    line(renderer.scene, [origin[0] + offset, origin[1] - .15, z],
                         [origin[0] + offset, origin[1] + .15, z], shade)
                    line(renderer.scene, [origin[0] - .15, origin[1] + offset, z],
                         [origin[0] + .15, origin[1] + offset, z], shade)
                for axis in range(2):
                    begin, end = origin.copy(), origin.copy()
                    begin[axis] -= .004
                    end[axis] += .004
                    begin[2] = end[2] = z + .0001
                    line(renderer.scene, begin, end, [.9, .25, .12, 1], width=2.)
                trail = states[side][:at + 1:20, :3].astype(float)
                trail[:, 2] = z + .00015
                for begin, end in zip(trail[:-1], trail[1:]):
                    if np.linalg.norm(end - begin) > 1e-7:
                        line(renderer.scene, begin, end, trajectory_colors[side], width=2.)
                canvas.paste(Image.fromarray(renderer.render().copy()), (x, 132))
                summary = metrics[side]
                tail_mm = summary["last_second"]["max_position_mm"]
                tail = f"{tail_mm:.3f}" if tail_mm >= .001 else "<0.001"
                draw.text((x + 22, 588),
                          f"全 5 秒最大位移 {summary['full']['max_position_mm']:.3f} mm"
                          f"  |  最后 1 秒 {tail} mm", font=small, fill=colors[side])
            left, right, top, bottom = 80, 1385, 652, 775
            draw.text((22, 619), "相对初始位置的距离（mm）", font=small, fill="#c3cfdf")
            for value in np.linspace(0, max_plot, 5):
                y = bottom - value / max_plot * (bottom - top)
                draw.line((left, y, right, y), fill="#344151")
                draw.text((28, y - 12), f"{value:g}", font=small, fill="#bbc8d7")
            for value in range(round(duration) + 1):
                x = left + value / duration * (right - left)
                draw.text((x - 8, bottom + 5), str(value), font=small, fill="#bbc8d7")
            sample = np.unique(np.r_[np.arange(0, at + 1, 10), at])
            if len(sample) > 1:
                for side in range(2):
                    points = [(left + i * dt / duration * (right - left),
                               bottom - distances[side][i] / max_plot * (bottom - top))
                              for i in sample]
                    draw.line(points, fill=colors[side], width=3)
            draw.text((22, 820), "原速 · 固定镜头 · 桌面每格 1 cm · 未放大位移 · 无手接触"
                      " · 逐毫秒实测轨迹重绘", font=small, fill="#c3cfdf")
            return canvas

        frame(len(states[0]) - 1).save(args.output / "comparison.png")
        frame(0).save(args.output / "initial.png")
        if not args.preview_only:
            video = args.output / "comparison.mp4"
            ffmpeg = repository_root() / ".venv/bin/ffmpeg"
            command = [str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-pixel_format", "rgb24", "-video_size", "1440x860", "-framerate",
                       str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
                       "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for at in indices:
                    encoder.stdin.write(np.asarray(frame(int(at))).tobytes())
                encoder.stdin.close()
                if encoder.wait(timeout=60):
                    raise RuntimeError("FFmpeg encoding failed")
            subprocess.run([str(ffmpeg), "-v", "error", "-i", str(video),
                            "-f", "null", "-"], check=True)
    report = {
        "object_id": object_id, "scale": scale, "world": args.world,
        "duration_s": duration, "physics_dt": dt, "fps": fps, "frames": len(indices),
        "seed": reports[0]["seed"], "initial_object_state_equal": True,
        "only_configuration_difference": "simulation.warp_collision_kernel: legacy -> support_v1",
        "saved_pose_rendering": True, "dynamics_resimulated": False,
        "robot_or_other_object_contact_frames": [int((c[:, 1:] > 0).any(axis=1).sum())
                                                  for c in contacts],
        "metrics": dict(zip(("before", "after"), metrics)),
        "source_runs": [str(path) for path in runs],
        "source_report_sha256": [sha256(path / "report.json") for path in runs],
        "source_configuration_sha256": [sha256(path / "configuration.json") for path in runs],
        "script_sha256": sha256(Path(__file__)),
        "mesh_sha256": bank.variants[0].source_sha256,
        "recorded_position_dtype": str(states[0].dtype),
        "note": "Zero recorded displacement describes float32 resolution, not exact physical rest.",
    }
    np.savez_compressed(args.output / "recorded_motion.npz", before=states[0], after=states[1],
                        before_contacts=contacts[0], after_contacts=contacts[1], dt=dt)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
