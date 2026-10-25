"""GPU equivalent of surfaces.InnerSurfaces; no contact enters student observations."""

import numpy as np
import warp as wp


@wp.func
def cad_surface_accepts(mesh: wp.uint64, point: wp.vec3, normal: wp.vec3,
                        tolerance: float, normal_cosine: float):
    query = wp.mesh_query_point_no_sign(mesh, point, tolerance)
    if query.result:
        va = wp.mesh_eval_position(mesh, query.face, 1.0, 0.0)
        vb = wp.mesh_eval_position(mesh, query.face, 0.0, 1.0)
        vc = wp.mesh_eval_position(mesh, query.face, 0.0, 0.0)
        cad_normal = wp.normalize(wp.cross(vb - va, vc - va))
        return wp.abs(wp.dot(cad_normal, normal)) >= normal_cosine
    return False


@wp.func
def dual_surface_accepts(
    distance: float, position: wp.vec3, normal_world: wp.vec3,
    hand_rotation: wp.mat33, hand_position: wp.vec3, hand_mesh: wp.uint64, axis: wp.vec3,
    object_rotation: wp.mat33, object_position: wp.vec3, object_mesh: wp.uint64,
    tolerance: float, normal_cosine: float,
):
    if hand_mesh == wp.uint64(0) or object_mesh == wp.uint64(0):
        return False
    rotation = wp.transpose(hand_rotation)
    normal = rotation * normal_world
    if wp.dot(normal, axis) < normal_cosine:
        return False
    # mjContact.pos is the midpoint; recover each side's own surface witness.
    hand_point = rotation * (position - 0.5 * distance * normal_world - hand_position)
    if not cad_surface_accepts(hand_mesh, hand_point, normal, tolerance, normal_cosine):
        return False
    rotation_object = wp.transpose(object_rotation)
    object_point = rotation_object * (
        position + 0.5 * distance * normal_world - object_position
    )
    return cad_surface_accepts(object_mesh, object_point, rotation_object * (-normal_world),
                               tolerance, normal_cosine)


@wp.kernel
def contact_links(
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i),
    position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    geom_body: wp.array(dtype=int),
    body_link: wp.array(dtype=int),
    body_position: wp.array2d(dtype=wp.vec3),
    body_rotation: wp.array2d(dtype=wp.mat33),
    mesh_ids: wp.array(dtype=wp.uint64),
    axes: wp.array(dtype=wp.vec3),
    object_body: int,
    tolerance: float,
    normal_cosine: float,
    any_contact: wp.array2d(dtype=float),
    inner_contact: wp.array2d(dtype=float),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    w = world[contact]
    ga, gb = geoms[contact][0], geoms[contact][1]
    if ga < 0 or gb < 0:
        return
    for side in range(2):
        geom = int(geoms[contact][side])
        hand = int(geom_body[geom])
        other = int(geom_body[int(geoms[contact][1 - side])])
        sign = float(1 - 2 * side)
        link = body_link[hand]
        if link >= 0 and body_link[other] < 0:
            wp.atomic_max(any_contact, w, link, 1.0)
            if other == object_body and mesh_ids[geom] != wp.uint64(0):
                rotation = wp.transpose(body_rotation[w, hand])
                normal_world = sign * wp.vec3(
                    frame[contact][0, 0], frame[contact][0, 1], frame[contact][0, 2]
                )
                normal = rotation * normal_world
                if wp.dot(normal, axes[geom]) >= normal_cosine:
                    point = rotation * (position[contact] - body_position[w, hand])
                    query = wp.mesh_query_point_no_sign(mesh_ids[geom], point, tolerance)
                    if query.result:
                        va = wp.mesh_eval_position(mesh_ids[geom], query.face, 1.0, 0.0)
                        vb = wp.mesh_eval_position(mesh_ids[geom], query.face, 0.0, 1.0)
                        vc = wp.mesh_eval_position(mesh_ids[geom], query.face, 0.0, 0.0)
                        cad_normal = wp.normalize(wp.cross(vb - va, vc - va))
                        if wp.abs(wp.dot(cad_normal, normal)) >= normal_cosine:
                            wp.atomic_max(inner_contact, w, link, 1.0)


@wp.kernel
def dual_contact_links(
    count: wp.array(dtype=int), world: wp.array(dtype=int), distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i), position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33), geom_body: wp.array(dtype=int),
    body_link: wp.array(dtype=int), body_position: wp.array2d(dtype=wp.vec3),
    body_rotation: wp.array2d(dtype=wp.mat33), mesh_ids: wp.array(dtype=wp.uint64),
    axes: wp.array(dtype=wp.vec3), object_body: int, tolerance: float, normal_cosine: float,
    geom_mesh: wp.array2d(dtype=int), geom_position: wp.array2d(dtype=wp.vec3),
    geom_rotation: wp.array2d(dtype=wp.mat33), object_mesh_ids: wp.array(dtype=wp.uint64),
    object_surface_geom: wp.array(dtype=int),
    any_contact: wp.array2d(dtype=float), inner_contact: wp.array2d(dtype=float),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    ga, gb = geoms[contact][0], geoms[contact][1]
    if ga < 0 or gb < 0:
        return
    w = world[contact]
    for side in range(2):
        geom = int(geoms[contact][side])
        other_geom = int(geoms[contact][1 - side])
        hand = int(geom_body[geom])
        other = int(geom_body[other_geom])
        link = int(body_link[hand])
        if link >= 0 and body_link[other] < 0:
            wp.atomic_max(any_contact, w, link, 1.0)
            source_geom = int(object_surface_geom[other_geom])
            mesh = int(geom_mesh[w, source_geom])
            if other == object_body and mesh >= 0:
                sign = float(1 - 2 * side)
                normal = sign * wp.vec3(frame[contact][0, 0], frame[contact][0, 1],
                                        frame[contact][0, 2])
                if dual_surface_accepts(
                    distance[contact], position[contact], normal,
                    body_rotation[w, hand], body_position[w, hand], mesh_ids[geom], axes[geom],
                    geom_rotation[w, source_geom], geom_position[w, source_geom],
                    object_mesh_ids[mesh], tolerance, normal_cosine,
                ):
                    wp.atomic_max(inner_contact, w, link, 1.0)


class DeviceContacts:
    def __init__(self, physics, surfaces, index, *, object_meshes=()):
        model, worlds = physics.cpu_model, physics.worlds
        self.physics, self.surfaces, self.index = physics, surfaces, index
        lookup = np.full(model.nbody, -1, dtype=np.int32)
        for link, body in enumerate(index.contact_bodies):
            lookup[body] = link
        self.body_link = wp.array(lookup, dtype=int, device=physics.device)
        self.meshes = []
        ids = np.zeros(model.ngeom, dtype=np.uint64)
        axes = np.zeros((model.ngeom, 3), dtype=np.float32)
        for geom, surface in surfaces.surfaces.items():
            mesh = wp.Mesh(
                points=wp.array(surface.vertices, dtype=wp.vec3, device=physics.device),
                indices=wp.array(surface.faces.ravel(), dtype=int, device=physics.device),
            )
            self.meshes.append(mesh)
            ids[geom] = mesh.id
            axes[geom] = surface.volar_axis
        self.mesh_ids = wp.array(ids, dtype=wp.uint64, device=physics.device)
        self.axes = wp.array(axes, dtype=wp.vec3, device=physics.device)
        source_geoms = np.arange(model.ngeom, dtype=np.int32)
        for geom, source in surfaces.object_surface_geoms.items():
            source_geoms[geom] = source
        self.object_surface_geom = wp.array(source_geoms, dtype=int, device=physics.device)
        self.object_mesh_ids = None
        if surfaces.contact_mode == "dual_surface_witness_v1":
            object_ids = np.zeros(model.nmesh, dtype=np.uint64)
            for mesh in sorted(set(object_meshes)):
                va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
                cad = wp.Mesh(
                    points=wp.array(model.mesh_vert[va:va + vn], dtype=wp.vec3,
                                    device=physics.device),
                    indices=wp.array(model.mesh_face[fa:fa + fn].ravel(), dtype=int,
                                     device=physics.device),
                )
                self.meshes.append(cad)
                object_ids[mesh] = cad.id
            self.object_mesh_ids = wp.array(object_ids, dtype=wp.uint64, device=physics.device)
        self.any = wp.zeros((worlds, len(index.contact_bodies)), dtype=float, device=physics.device)
        self.inner = wp.zeros_like(self.any)

    def object_inputs(self):
        p = self.physics
        return [p.model.geom_dataid, p.data.geom_xpos, p.data.geom_xmat, self.object_mesh_ids,
                self.object_surface_geom]

    def update(self):
        p = self.physics
        c, d, m = p.data.contact, p.data, p.model
        self.any.zero_()
        self.inner.zero_()
        inputs = [
                d.nacon,
                c.worldid,
                c.dist,
                c.geom,
                c.pos,
                c.frame,
                m.geom_bodyid,
                self.body_link,
                d.xpos,
                d.xmat,
                self.mesh_ids,
                self.axes,
                self.index.object_body,
                self.surfaces.tolerance,
                self.surfaces.normal_cosine,
        ]
        kernel = contact_links
        if self.object_mesh_ids is not None:
            kernel = dual_contact_links
            inputs.extend(self.object_inputs())
        wp.launch(
            kernel, dim=c.dist.shape[0], device=p.device,
            inputs=[*inputs, self.any, self.inner],
        )
        return wp.to_torch(self.any), wp.to_torch(self.inner)
