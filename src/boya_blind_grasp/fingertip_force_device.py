"""Read-only reduction of native contact forces; no object-state inputs."""

import warp as wp


@wp.kernel
def sum_tip_forces(
    count: wp.array(dtype=int), world: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i), geom_body: wp.array(dtype=int),
    body_tip: wp.array(dtype=int), tip_site: wp.array(dtype=int),
    rotation: wp.array2d(dtype=wp.mat33),
    spatial_force: wp.array(dtype=wp.spatial_vector),
    out: wp.array2d(dtype=wp.vec3),
):
    contact = wp.tid()
    if contact >= count[0]:
        return
    w = world[contact]
    force_world = wp.spatial_top(spatial_force[contact])
    for side in range(2):
        geom = int(geoms[contact][side])
        if geom >= 0:
            tip = int(body_tip[geom_body[geom]])
            if tip >= 0:
                force_local = wp.transpose(rotation[w, tip_site[tip]]) * force_world
                wp.atomic_add(out, w, tip, float(2 * side - 1) * force_local)
