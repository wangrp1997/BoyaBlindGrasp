"""Consistent CAD views, with contact geometry deliberately hidden from display."""

import struct
import zlib

import mujoco
import numpy as np


def render_option():
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    option.sitegroup[:] = 0
    return option


def configure_camera(camera, env, view):
    palm = env.data.site_xpos[env.index.palm_site]
    if view == "overview":
        camera.lookat[:] = [-0.20, 0.02, 0.95]
        camera.distance, camera.azimuth, camera.elevation = 2.45, 135, -22
    elif view == "assembly":
        flange = env.data.xpos[env.model.body("tool0").id]
        camera.lookat[:] = (flange + palm) / 2 + [0.035, 0, 0]
        camera.distance, camera.azimuth, camera.elevation = 0.78, 120, -18
    elif view == "hand":
        camera.lookat[:] = palm + [0.035, 0, -0.02]
        camera.distance, camera.azimuth, camera.elevation = 0.43, 135, -30
    elif view == "reverse":
        camera.lookat[:] = [-0.20, 0.02, 0.95]
        camera.distance, camera.azimuth, camera.elevation = 2.45, 45, -22
    else:
        raise ValueError(f"Unknown camera view: {view}")


def write_png(path, pixels):
    """Write an RGB PNG without an extra runtime image dependency."""
    pixels = np.asarray(pixels, dtype=np.uint8)

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", pixels.shape[1], pixels.shape[0], 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
