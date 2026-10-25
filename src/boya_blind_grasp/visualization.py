"""Consistent CAD views, with contact geometry deliberately hidden from display."""

import struct
import zlib

import mujoco
import numpy as np


def set_recorded_object_geometry(model, object_geoms, variant):
    """Select an asset for offline rendering/contact checks, never stepping it.

    CPU compilation can mark a geom as identical to its body's inertial frame.
    Swapping mesh transforms invalidates that shortcut. Use general geom frame
    composition, as Warp does, without changing recorded state or body inertia.
    """
    proxies = getattr(variant, "proxy_geometry", None)
    source_geoms = object_geoms[1:] if proxies else object_geoms
    for geom in source_geoms:
        model.geom_dataid[geom] = variant.mesh_id
        model.geom_matid[geom] = variant.material_id
        for field, value in variant.geom.items():
            getattr(model, field)[geom] = value
        model.geom_sameframe[geom] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    if proxies:
        geoms, ids = list(proxies["geoms"]), proxies["ids"]
        for name, values in proxies["fields"].items():
            getattr(model, name)[geoms] = values
        active = ids >= 0
        model.geom_dataid[geoms] = np.where(active, ids, ids[0])
        model.geom_contype[geoms] = active.astype(np.int32)
        model.geom_conaffinity[geoms] = 3 * active.astype(np.int32)
        model.geom_sameframe[geoms] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE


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
