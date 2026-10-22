"""Replay audited joint poses on actual Boya CAD; gold lines show target landmarks.

This imposes configurations for visualization. It is not a physical grasp rollout
or a real-time replay; source frame indices and clip changes remain visible.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.retargeting import MODES, BoyaHandGeometry
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.visualization import render_option, write_png


def add_targets(scene, points):
    for start in (1, 5, 9, 13, 17):
        for a, b in [(0, start), *[(j, j + 1) for j in range(start, start + 3)]]:
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).ravel(),
                np.array([1.0, 0.65, 0.05, 0.85], dtype=np.float32),
            )
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0006, points[a], points[b])
            scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    arrays = np.load(args.report.parent / report["arrays"], allow_pickle=False)
    poses, targets = arrays["postures"], arrays["targets"]
    records = json.loads(str(arrays["records"]))
    count = min(len(records), args.limit or len(records))
    ffmpeg = shutil.which("ffmpeg") or str(
        repository_root() / "downloads/tools/ffmpeg-reader/bin/ffmpeg"
    )
    geometry = BoyaHandGeometry()
    option = render_option()
    hand = set(geometry.index.contact_bodies)
    for geom in range(geometry.model.ngeom):
        if int(geometry.model.geom_bodyid[geom]) not in hand:
            geometry.model.geom_rgba[geom, 3] = 0
    geometry.forward(geometry.neutral)
    palm = geometry.data.xpos[geometry.body_ids[0]].copy()
    rotation = geometry.data.xmat[geometry.body_ids[0]].reshape(3, 3).copy()
    camera = mujoco.MjvCamera()
    camera.lookat[:] = palm + rotation @ [0, 0.015, 0.105]
    camera.distance, camera.azimuth, camera.elevation = 0.40, 225, 60
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x480",
        "-r",
        str(args.fps),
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
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    worst = max(
        range(count),
        key=lambda i: max(
            report["modes"][mode]["rows"][i].get("self_penetration_m", 0) for mode in MODES
        ),
    )
    with args.output.with_suffix(".encoder.log").open("w+") as log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            with mujoco.Renderer(geometry.model, height=480, width=640) as renderer:
                for i in range(count):
                    pictures = []
                    for j, mode in enumerate(MODES):
                        posture = poses[j, i]
                        geometry.forward(
                            posture if np.isfinite(posture).all() else geometry.neutral
                        )
                        renderer.update_scene(geometry.data, camera=camera, scene_option=option)
                        add_targets(renderer.scene, targets[i] @ rotation.T + palm)
                        pictures.append(renderer.render().copy())
                    picture = Image.fromarray(np.concatenate(pictures, axis=1))
                    draw = ImageDraw.Draw(picture)
                    record = records[i]
                    for j, mode in enumerate(MODES):
                        row = report["modes"][mode]["rows"][i]
                        x = j * 640
                        draw.rectangle((x, 0, x + 639, 82), fill=(20, 20, 20))
                        error = row.get("tip_rmse_m", float("nan")) * 1000
                        penetration = row.get("self_penetration_m", 0) * 1000
                        text = (
                            f"{mode.upper()} | tip {error:.2f} mm | self {penetration:.2f} mm\n"
                            f"{record['subject']} / frame {record['frame']} / {record['split']}\n"
                            "KINEMATIC AUDIT - sampled replay - gold: normalized target"
                        )
                        draw.multiline_text((x + 10, 5), text, font=font, fill="white", spacing=3)
                    pixels = np.asarray(picture)
                    encoder.stdin.write(pixels.tobytes())
                    if i == worst:
                        write_png(args.output.with_name(args.output.stem + "_worst.png"), pixels)
                    if i == 0:
                        write_png(args.output.with_suffix(".png"), pixels)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg failed: {log.name}")
        finally:
            if encoder.poll() is None:
                encoder.terminate()
                encoder.wait()
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(args.output), "-progress", "pipe:1", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    counts = [
        int(line.split("=")[1]) for line in decoded.stdout.splitlines() if line.startswith("frame=")
    ]
    if not counts or counts[-1] != count:
        raise RuntimeError("Decoded video frame count differs from audit replay")
    metadata = {
        "frames": count,
        "decoded_frames": counts[-1],
        "fps": args.fps,
        "seconds": count / args.fps,
        "resolution": [1920, 480],
        "sha256": sha256(args.output),
        "report_sha256": sha256(args.report),
        "physical_rollout": False,
        "real_time_replay": False,
        "gold_overlay": "bone-normalized target; not raw human or object contacts",
        "worst_frame_index": worst,
    }
    args.output.with_suffix(".video.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
