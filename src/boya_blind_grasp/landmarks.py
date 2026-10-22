"""Explicit landmark semantics and rigid registration for offline diagnostics.

DexYCB names are copied literally from NVlabs' toolkit. In particular its thumb
uses mcp/pip/dip names; these names alone do not establish anatomical equivalence
to Boya's four thumb axes. No alternative correspondence is silently selected.
"""

import numpy as np

from .prior import DEXYCB_FINGERS

HUMAN_NAMES = ("wrist",) + tuple(
    f"{finger}_{part}"
    for finger in ("thumb", "index", "middle", "ring", "little")
    for part in ("mcp", "pip", "dip", "tip")
)
PALM_ANCHORS = np.array([5, 9, 13, 17])
SKELETON_EDGES = tuple(
    edge
    for indices in DEXYCB_FINGERS.values()
    for edge in [(0, indices[0]), *zip(indices[:-1], indices[1:], strict=True)]
)


def rigid_alignment(source, target):
    """Fit target = source @ R.T + t, without scale or reflection.

    A planar palm is sufficient. Collinear/coincident anchors leave rotation
    unidentifiable and are rejected rather than given an arbitrary alignment.
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if (
        source.ndim != 2
        or source.shape != target.shape
        or source.shape[1] != 3
        or len(source) < 3
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected matching finite Nx3 anchors, N >= 3")
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("Palm anchors must not be collinear")
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    translation = target.mean(axis=0) - rotation @ source.mean(axis=0)
    return rotation, translation
