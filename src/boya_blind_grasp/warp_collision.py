"""Versioned, process-local collision precision for MuJoCo Warp 3.16.

The discrete GJK construction follows the upstream collision_gjk algorithm;
support and closest-simplex algebra remain in float64 through convergence.
"""

import hashlib
import importlib.metadata
import math
from pathlib import Path

import warp as wp
from mujoco_warp._src import collision_convex
from mujoco_warp._src import collision_gjk as gjk
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.types import mat43

ORIGINAL_SUPPORT = gjk.support
ORIGINAL_PHASE = gjk.gjk_phase
_ACTIVE_MODE = None
_UPSTREAM_SHA256 = {
    "collision_gjk.py": "c288f8f37e4b7f8f9e0e48a92a46c3eee0d0efc6dd7fac65bba2522e11f39e48",
    "collision_convex.py": "3fd288f0cab3f5f444924d724362fd2cd2eab1281ab2dcb6bc3b48b9b3f30b92",
}
mat43d = wp.types.matrix(shape=(4, 3), dtype=wp.float64)


@wp.struct
class WideSupport:
    point: wp.vec3d
    cached_index: int
    vertex_index: int


@wp.func
def wide_support(geom: Geom, kind: int, direction: wp.vec3d) -> WideSupport:
    result = WideSupport()
    result.cached_index = -1
    result.vertex_index = -1
    local = wp.transpose(wp.mat33d(geom.rot)) @ direction
    if kind == 6:
        corner = wp.vec3d()
        for axis in range(3):
            positive = local[axis] >= wp.float64(0.0)
            corner[axis] = wp.where(
                positive, wp.float64(geom.size[axis]), -wp.float64(geom.size[axis])
            )
            if positive:
                result.vertex_index += 1 << axis
        result.vertex_index += 1
        result.point = wp.mat33d(geom.rot) @ corner + wp.vec3d(geom.pos)
        return result
    if kind != 7:
        source = ORIGINAL_SUPPORT(geom, kind, wp.vec3(direction))
        result.point = wp.vec3d(source.point)
        result.cached_index = source.cached_index
        result.vertex_index = source.vertex_index
        return result
    best = wp.float64(-1e30)
    selected = int(0)
    if geom.graphadr < 0 or geom.vertnum < 10:
        for i in range(geom.vertnum):
            value = wp.dot(wp.vec3d(geom.vert[geom.vertadr + i]), local)
            if value > best:
                best, selected = (value, i)
        result.cached_index = geom.vertadr + selected
        result.vertex_index = selected
    else:
        count = geom.graph[geom.graphadr]
        edge_start = geom.graphadr + 2
        ids = edge_start + count
        edges = ids + count
        selected = wp.where(geom.index >= 0, geom.index, 0)
        vertex = geom.graph[ids + selected]
        best = wp.dot(wp.vec3d(geom.vert[geom.vertadr + vertex]), local)
        previous = int(-1)
        while previous != selected:
            previous = selected
            edge = geom.graph[edge_start + selected]
            other = geom.graph[edges + edge]
            while other >= 0:
                vertex = geom.graph[ids + other]
                value = wp.dot(wp.vec3d(geom.vert[geom.vertadr + vertex]), local)
                if value > best:
                    best, selected = (value, other)
                edge += 1
                other = geom.graph[edges + edge]
        result.cached_index = selected
        result.vertex_index = geom.graph[ids + selected]
    point = wp.vec3d(geom.vert[geom.vertadr + result.vertex_index])
    result.point = wp.mat33d(geom.rot) @ point + wp.vec3d(geom.pos)
    if geom.margin > 0.0:
        result.point += direction * wp.float64(0.5 * geom.margin)
    return result


@wp.func
def mesh_support(geom: Geom, kind: int, direction: wp.vec3) -> gjk.SupportPoint:
    if kind != 7:
        return ORIGINAL_SUPPORT(geom, kind, direction)
    source = wide_support(geom, kind, wp.vec3d(direction))
    result = gjk.SupportPoint()
    result.point = wp.vec3(source.point)
    result.cached_index = source.cached_index
    result.vertex_index = source.vertex_index
    return result


@wp.func
def _edge_weights(a: wp.vec3d, b: wp.vec3d) -> wp.vec2d:
    delta = b - a
    norm = wp.dot(delta, delta)
    t = wp.float64(0.0)
    if norm > wp.float64(0.0):
        t = wp.clamp(-wp.dot(a, delta) / norm, wp.float64(0.0), wp.float64(1.0))
    return wp.vec2d(wp.float64(1.0) - t, t)


@wp.func
def _triangle_weights64(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.vec3d:
    normal = wp.cross(b - a, c - a)
    norm = wp.dot(normal, normal)
    if norm > wp.float64(0.0):
        point = normal * (wp.dot(normal, a) / norm)
        u = wp.dot(wp.cross(b - point, c - point), normal) / norm
        v = wp.dot(wp.cross(c - point, a - point), normal) / norm
        w = wp.float64(1.0) - u - v
        if u >= wp.float64(0.0) and v >= wp.float64(0.0) and (w >= wp.float64(0.0)):
            return wp.vec3d(u, v, w)
    edge = _edge_weights(a, b)
    point = edge[0] * a + edge[1] * b
    distance = wp.dot(point, point)
    result = wp.vec3d(edge[0], edge[1], wp.float64(0.0))
    edge = _edge_weights(a, c)
    point = edge[0] * a + edge[1] * c
    candidate = wp.dot(point, point)
    if candidate < distance:
        distance = candidate
        result = wp.vec3d(edge[0], wp.float64(0.0), edge[1])
    edge = _edge_weights(b, c)
    point = edge[0] * b + edge[1] * c
    if wp.dot(point, point) < distance:
        result = wp.vec3d(wp.float64(0.0), edge[0], edge[1])
    return result


@wp.func
def triangle_weights(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    return wp.vec3(_triangle_weights64(wp.vec3d(a), wp.vec3d(b), wp.vec3d(c)))


@wp.func
def segment_weights(a: wp.vec3, b: wp.vec3) -> wp.vec2:
    return wp.vec2(_edge_weights(wp.vec3d(a), wp.vec3d(b)))


@wp.func
def _tetrahedron_weights64(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.vec4d:
    ad, bd, cd = (a - d, b - d, c - d)
    denominator = wp.dot(ad, wp.cross(bd, cd))
    if denominator != wp.float64(0.0):
        u = wp.dot(-d, wp.cross(bd, cd)) / denominator
        v = wp.dot(ad, wp.cross(-d, cd)) / denominator
        w = wp.dot(ad, wp.cross(bd, -d)) / denominator
        t = wp.float64(1.0) - u - v - w
        if (
            u >= wp.float64(0.0)
            and v >= wp.float64(0.0)
            and (w >= wp.float64(0.0))
            and (t >= wp.float64(0.0))
        ):
            return wp.vec4d(u, v, w, t)
    weights = _triangle_weights64(a, b, c)
    point = weights[0] * a + weights[1] * b + weights[2] * c
    distance = wp.dot(point, point)
    result = wp.vec4d(weights[0], weights[1], weights[2], wp.float64(0.0))
    weights = _triangle_weights64(a, b, d)
    point = weights[0] * a + weights[1] * b + weights[2] * d
    candidate = wp.dot(point, point)
    if candidate < distance:
        distance = candidate
        result = wp.vec4d(weights[0], weights[1], wp.float64(0.0), weights[2])
    weights = _triangle_weights64(a, c, d)
    point = weights[0] * a + weights[1] * c + weights[2] * d
    candidate = wp.dot(point, point)
    if candidate < distance:
        distance = candidate
        result = wp.vec4d(weights[0], wp.float64(0.0), weights[1], weights[2])
    weights = _triangle_weights64(b, c, d)
    point = weights[0] * b + weights[1] * c + weights[2] * d
    if wp.dot(point, point) < distance:
        result = wp.vec4d(wp.float64(0.0), weights[0], weights[1], weights[2])
    return result


@wp.func
def tetrahedron_weights(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.vec4:
    return wp.vec4(_tetrahedron_weights64(wp.vec3d(a), wp.vec3d(b), wp.vec3d(c), wp.vec3d(d)))


@wp.func
def precise_gjk(
    iterations: int,
    geom1: Geom,
    geom2: Geom,
    type1: int,
    type2: int,
    x1: wp.vec3,
    x2: wp.vec3,
    cutoff: float,
) -> gjk.GJKResult:
    """Discrete GJK fallback, keeping support/projection/stopping algebra in float64."""
    points, points1, points2 = (mat43d(), mat43d(), mat43d())
    ids1, ids2 = (wp.vec4i(), wp.vec4i())
    count, weights = (
        int(0),
        wp.vec4d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)),
    )
    point = wp.vec3d(x1) - wp.vec3d(x2)
    norm, previous = (wp.length(point), wp.float64(0.0))
    result = gjk.GJKResult()
    for _ in range(iterations):
        if norm < wp.float64(1e-15) or wp.abs(norm - previous) < wp.float64(1e-15):
            break
        direction = point / norm
        first = wide_support(geom1, type1, -direction)
        second = wide_support(geom2, type2, direction)
        points1[count] = first.point
        points2[count] = second.point
        ids1[count] = first.vertex_index
        ids2[count] = second.vertex_index
        geom1.index = first.cached_index
        geom2.index = second.cached_index
        points[count] = first.point - second.point
        if wp.dot(point, point - points[count]) < wp.float64(0.0):
            break
        lower = wp.dot(point, points[count])
        if lower > wp.float64(0.0) and lower >= wp.float64(cutoff) * norm:
            result.separated = True
            result.dist = 1e30
            result.index1 = geom1.index
            result.index2 = geom2.index
            return result
        if count == 0:
            weights = wp.vec4d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        elif count == 1:
            edge = _edge_weights(points[0], points[1])
            weights = wp.vec4d(edge[0], edge[1], wp.float64(0.0), wp.float64(0.0))
        elif count == 2:
            tri = _triangle_weights64(points[0], points[1], points[2])
            weights = wp.vec4d(tri[0], tri[1], tri[2], wp.float64(0.0))
        else:
            weights = _tetrahedron_weights64(points[0], points[1], points[2], points[3])
        count = 0
        for i in range(4):
            if weights[i] > wp.float64(0.0):
                points[count] = points[i]
                points1[count] = points1[i]
                points2[count] = points2[i]
                ids1[count] = ids1[i]
                ids2[count] = ids2[i]
                weights[count] = weights[i]
                count += 1
        previous, point = (norm, wp.vec3d())
        for i in range(count):
            point += weights[i] * points[i]
        norm = wp.length(point)
        if count == 4:
            break
    if norm > wp.float64(0.0):
        direction = point / norm
        first = wide_support(geom1, type1, -direction)
        second = wide_support(geom2, type2, direction)
        result.separated = wp.dot(point, first.point - second.point) > wp.float64(0.0)
    result.dist = wp.where(count == 4 and (not result.separated), 0.0, float(norm))
    result.dim = count
    result.index1 = geom1.index
    result.index2 = geom2.index
    witness1, witness2 = (wp.vec3d(), wp.vec3d())
    for i in range(count):
        witness1 += weights[i] * points1[i]
        witness2 += weights[i] * points2[i]
        result.simplex[i] = wp.vec3(points[i])
        result.simplex1[i] = wp.vec3(points1[i])
        result.simplex2[i] = wp.vec3(points2[i])
        result.simplex_index1[i] = ids1[i]
        result.simplex_index2[i] = ids2[i]
    result.x1 = wp.vec3(witness1)
    result.x2 = wp.vec3(witness2)
    return result


@wp.func
def robust_gjk_phase(
    tolerance: float,
    cutoff: float,
    iterations: int,
    geom1: Geom,
    geom2: Geom,
    type1: int,
    type2: int,
    x1: wp.vec3,
    x2: wp.vec3,
):
    discrete = (type1 == 6 or type1 == 7) and (type2 == 6 or type2 == 7)
    if discrete and geom1.margin == 0.0 and geom2.margin == 0.0:
        result = precise_gjk(iterations, geom1, geom2, type1, type2, x1, x2, cutoff)
        geom1.index = result.index1
        geom2.index = result.index2
        needs = result.dist <= tolerance and result.dim >= 2 and (not result.separated)
        return (
            needs,
            float(result.dist),
            1,
            wp.vec3(result.x1),
            wp.vec3(result.x2),
            result,
            geom1,
            geom2,
        )
    return ORIGINAL_PHASE(tolerance, cutoff, iterations, geom1, geom2, type1, type2, x1, x2)


@wp.func
def linear_combine(n: int, weights: wp.vec4, points: mat43) -> wp.vec3:
    result = wp.vec3d()
    for i in range(n):
        result += wp.float64(weights[i]) * wp.vec3d(points[i])
    return wp.vec3(result)


@wp.func
def direction_support(
    geom1: Geom,
    geom2: Geom,
    type1: int,
    type2: int,
    point: wp.vec3,
    norm: float,
    simplex: mat43,
    count: int,
    discrete: bool,
):
    direction = point / norm
    return (gjk.support(geom1, type1, -direction), gjk.support(geom2, type2, direction))


@wp.func
def best_aligned_faces(
    normals1: wp.array[wp.vec3], count1: int, normals2: wp.array[wp.vec3], count2: int
) -> tuple[int, wp.vec2i]:
    found, result = (int(0), wp.vec2i())
    best = float(-wp.static(math.cos(0.0889)))
    for i in range(count1):
        for j in range(count2):
            value = wp.dot(normals1[i], normals2[j])
            if value < best:
                best, found, result = (value, 1, wp.vec2i(i, j))
    return (found, result)


def install_candidate(
    *,
    select_faces=True,
    precise_triangle=True,
    precise_simplex=False,
    exact_direction=False,
    precise_support=False,
    robust_fallback=False,
):
    """Process-local experiment; does not edit installed MuJoCo Warp files."""
    if select_faces:
        gjk._aligned_faces = best_aligned_faces
    if precise_triangle:
        gjk._S2D = triangle_weights
        gjk._linear_combine = linear_combine
    if precise_simplex:
        gjk._S1D = segment_weights
        gjk._S3D = tetrahedron_weights
    if exact_direction:
        gjk._gjk_support = direction_support
    if precise_support:
        gjk.support = mesh_support
    if robust_fallback:
        collision_convex.gjk_phase = robust_gjk_phase


def configure_collision_kernels(mode):
    """Select a pinned process-wide kernel version before any physics compilation.

    Warp caches generated CCD functions. Mixing kernel versions in one process
    would make legacy replay ambiguous, so historical runs use a fresh process.
    Installed package files remain read-only.
    """
    global _ACTIVE_MODE
    if mode not in ("legacy", "support_v1"):
        raise ValueError("Unknown Warp collision kernel mode")
    if _ACTIVE_MODE is not None:
        if _ACTIVE_MODE != mode:
            raise RuntimeError("Different Warp collision kernels require separate processes")
        return
    if mode == "support_v1":
        if importlib.metadata.version("mujoco-warp") != "3.16.0":
            raise RuntimeError("support_v1 requires the audited MuJoCo Warp 3.16.0")
        for module in (gjk, collision_convex):
            source = Path(module.__file__)
            if hashlib.sha256(source.read_bytes()).hexdigest() != _UPSTREAM_SHA256[source.name]:
                raise RuntimeError(f"Unsupported upstream collision source: {source.name}")
        gjk._aligned_faces = best_aligned_faces
        collision_convex.gjk_phase = robust_gjk_phase
    _ACTIVE_MODE = mode
