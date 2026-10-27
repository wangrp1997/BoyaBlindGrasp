"""External contact flags for failure/recovery; no contact reaches the student."""

import warp as wp


@wp.kernel
def hand_object_contacts(
    count: wp.array(dtype=int), world: wp.array(dtype=int), distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i), geom_body: wp.array(dtype=int),
    hand_body: wp.array(dtype=int), object_body: int, result: wp.array(dtype=int),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    a, b = geoms[contact][0], geoms[contact][1]
    if a < 0 or b < 0:
        return
    ba, bb = geom_body[a], geom_body[b]
    if ((ba == object_body and hand_body[bb] != 0)
            or (bb == object_body and hand_body[ba] != 0)):
        wp.atomic_max(result, world[contact], 1)


@wp.kernel
def object_floor_contacts(
    count: wp.array(dtype=int), world: wp.array(dtype=int), distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i), geom_body: wp.array(dtype=int), floor_geom: int,
    object_body: int, result: wp.array(dtype=int),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    a, b = geoms[contact][0], geoms[contact][1]
    if a < 0 or b < 0:
        return
    if ((a == floor_geom and geom_body[b] == object_body)
            or (b == floor_geom and geom_body[a] == object_body)):
        wp.atomic_max(result, world[contact], 1)
