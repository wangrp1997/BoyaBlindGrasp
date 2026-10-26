"""Versioned polygon-normal repair for compiled convex collision meshes.

MuJoCo issue #3691 / proposed PR #3692 identify normals obtained from nearly
collinear first-three outline vertices. The opt-in repair uses the vector area
of each complete outline (Newell's method), retaining the original point sets,
polygon topology, physical parameters and multiccd setting. Dependencies and
source assets are never edited. Triangular outlines retain compiler normals.
"""

import hashlib

import numpy as np


def polygon_normal_mode(simulation):
    mode = simulation.get("mesh_polygon_normal_mode", "compiled")
    if mode not in ("compiled", "newell_v1"):
        raise ValueError("Unknown compiled mesh polygon normal mode")
    return mode


def configure_polygon_normals(model, simulation):
    """Repair complete non-triangular outlines before CPU/GPU model copies."""
    if polygon_normal_mode(simulation) == "compiled":
        return None
    counts = {"polygons": 0, "non_triangular": 0, "degenerate": 0, "changed_over_1_deg": 0}
    maximum = 0.0
    for mesh in range(model.nmesh):
        first, count = int(model.mesh_polyadr[mesh]), int(model.mesh_polynum[mesh])
        if not count:
            continue
        polygons = slice(first, first + count)
        starts = model.mesh_polyvertadr[polygons]
        sizes = model.mesh_polyvertnum[polygons]
        begin, end = int(starts[0]), int(starts[-1] + sizes[-1])
        local_starts = starts - begin
        ids = model.mesh_polyvert[begin:end] + model.mesh_vertadr[mesh]
        points = model.mesh_vert[ids].astype(np.float64)
        # Subtract a local anchor before summation to avoid cancellation.
        points -= np.repeat(points[local_starts], sizes, axis=0)
        next_ids = np.arange(len(points)) + 1
        next_ids[local_starts + sizes - 1] = local_starts
        area = np.add.reduceat(np.cross(points, points[next_ids]), local_starts, axis=0)
        lengths = np.linalg.norm(area, axis=1)
        selected = sizes > 3
        degenerate = selected & (lengths < 1e-15)
        normals = area / np.maximum(lengths[:, None], 1e-15)
        normals[degenerate] = [1.0, 0.0, 0.0]
        old = model.mesh_polynormal[polygons]
        angles = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", old, normals), -1, 1)))
        counts["polygons"] += count
        counts["non_triangular"] += int(selected.sum())
        counts["degenerate"] += int(degenerate.sum())
        counts["changed_over_1_deg"] += int((selected & (angles > 1.0)).sum())
        maximum = max(maximum, float(angles[selected].max(initial=0.0)))
        old[selected] = normals[selected]
    return {
        "mode": "newell_v1",
        "method": "whole-outline vector area; triangular compiler normals retained",
        **counts,
        "max_angle_change_deg": maximum,
        "normals_sha256": hashlib.sha256(model.mesh_polynormal.tobytes()).hexdigest(),
    }
