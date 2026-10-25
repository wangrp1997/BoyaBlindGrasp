"""Read-only audit of original GPU contacts at the actual reward boundary.

The CAD predicate follows the active device contact mode. Every
capture checks its accepted-link flags against the original reward's flags;
the diagnostic never supplies flags or rewards to the task or policy.
"""

import numpy as np
import torch
import warp as wp

from .device_contacts import dual_surface_accepts

CONTACT_CATEGORIES = ("object_table", "hand_table", "hand_object", "hand_self")


@wp.kernel
def audit_contacts(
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
    table_geom: int,
    tolerance: float,
    normal_cosine: float,
    depth: wp.array2d(dtype=float),
    contacts: wp.array2d(dtype=int),
    accepted_depth: wp.array2d(dtype=float),
    accepted_min_depth: wp.array2d(dtype=float),
    accepted_count: wp.array2d(dtype=int),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    w = world[contact]
    ga, gb = geoms[contact][0], geoms[contact][1]
    if ga < 0 or gb < 0:
        return
    ba, bb = geom_body[ga], geom_body[gb]
    la, lb = body_link[ba], body_link[bb]
    category = int(-1)
    if (ba == object_body and gb == table_geom) or (bb == object_body and ga == table_geom):
        category = 0
    elif (la >= 0 and gb == table_geom) or (lb >= 0 and ga == table_geom):
        category = 1
    elif (la >= 0 and bb == object_body) or (lb >= 0 and ba == object_body):
        category = 2
    elif la >= 0 and lb >= 0:
        category = 3
    penetration = -distance[contact]
    if category >= 0:
        wp.atomic_max(depth, w, category, penetration)
        wp.atomic_add(contacts, w, category, 1)
    for side in range(2):
        geom = int(geoms[contact][side])
        hand = int(geom_body[geom])
        other = int(geom_body[int(geoms[contact][1 - side])])
        link = body_link[hand]
        if link >= 0 and other == object_body and mesh_ids[geom] != wp.uint64(0):
            rotation = wp.transpose(body_rotation[w, hand])
            sign = float(1 - 2 * side)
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
                        wp.atomic_max(accepted_depth, w, link, penetration)
                        wp.atomic_min(accepted_min_depth, w, link, penetration)
                        wp.atomic_add(accepted_count, w, link, 1)


@wp.kernel
def audit_dual_contacts(
    count: wp.array(dtype=int), world: wp.array(dtype=int), distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i), position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33), geom_body: wp.array(dtype=int),
    body_link: wp.array(dtype=int), body_position: wp.array2d(dtype=wp.vec3),
    body_rotation: wp.array2d(dtype=wp.mat33), mesh_ids: wp.array(dtype=wp.uint64),
    axes: wp.array(dtype=wp.vec3), object_body: int, tolerance: float, normal_cosine: float,
    geom_mesh: wp.array2d(dtype=int), geom_position: wp.array2d(dtype=wp.vec3),
    geom_rotation: wp.array2d(dtype=wp.mat33), object_mesh_ids: wp.array(dtype=wp.uint64),
    object_surface_geom: wp.array(dtype=int),
    depth: wp.array2d(dtype=float), minimum: wp.array2d(dtype=float),
    contacts: wp.array2d(dtype=int),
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
        source_geom = int(object_surface_geom[other_geom])
        mesh = int(geom_mesh[w, source_geom])
        if link >= 0 and other == object_body and mesh >= 0:
            sign = float(1 - 2 * side)
            normal = sign * wp.vec3(frame[contact][0, 0], frame[contact][0, 1],
                                    frame[contact][0, 2])
            if dual_surface_accepts(
                distance[contact], position[contact], normal,
                body_rotation[w, hand], body_position[w, hand], mesh_ids[geom], axes[geom],
                geom_rotation[w, source_geom], geom_position[w, source_geom],
                object_mesh_ids[mesh], tolerance, normal_cosine,
            ):
                wp.atomic_max(depth, w, link, -distance[contact])
                wp.atomic_min(minimum, w, link, -distance[contact])
                wp.atomic_add(contacts, w, link, 1)


class BoundaryRewardAudit:
    def __init__(self, env):
        self.env = env
        device = env.physics.device
        self.depth = wp.zeros((env.worlds, 4), dtype=float, device=device)
        self.count = wp.zeros((env.worlds, 4), dtype=int, device=device)
        shape = (env.worlds, len(env.index.contact_bodies))
        self.accepted_depth = wp.zeros(shape, dtype=float, device=device)
        self.accepted_min_depth = wp.full(shape, float("inf"), dtype=float, device=device)
        self.accepted_count = wp.zeros(shape, dtype=int, device=device)
        self.rows = []

    @torch.no_grad()
    def capture(self, result):
        env, physics = self.env, self.env.physics
        d, c, m, original = physics.data, physics.data.contact, physics.model, env.contacts
        for array in (self.depth, self.count, self.accepted_depth, self.accepted_count):
            array.zero_()
        self.accepted_min_depth.fill_(float("inf"))
        wp.launch(
            audit_contacts, dim=c.dist.shape[0], device=physics.device,
            inputs=[d.nacon, c.worldid, c.dist, c.geom, c.pos, c.frame, m.geom_bodyid,
                    original.body_link, d.xpos, d.xmat, original.mesh_ids, original.axes,
                    env.index.object_body, env.reference.model.geom("table").id,
                    original.surfaces.tolerance, original.surfaces.normal_cosine,
                    self.depth, self.count, self.accepted_depth, self.accepted_min_depth,
                    self.accepted_count],
        )
        if original.object_mesh_ids is not None:
            self.accepted_depth.zero_()
            self.accepted_count.zero_()
            self.accepted_min_depth.fill_(float("inf"))
            wp.launch(
                audit_dual_contacts, dim=c.dist.shape[0], device=physics.device,
                inputs=[d.nacon, c.worldid, c.dist, c.geom, c.pos, c.frame, m.geom_bodyid,
                        original.body_link, d.xpos, d.xmat, original.mesh_ids, original.axes,
                        env.index.object_body, original.surfaces.tolerance,
                        original.surfaces.normal_cosine, *original.object_inputs(),
                        self.accepted_depth, self.accepted_min_depth, self.accepted_count],
            )
        inner = wp.to_torch(original.inner)
        accepted = wp.to_torch(self.accepted_count) > 0
        if not torch.equal(accepted, inner.bool()):
            raise AssertionError("Audit CAD filter differs from original reward contacts")
        _, reward, terminated, truncated, info = result
        duration = env.task["evaluation_seconds"] if env.evaluation else env.task["episode_seconds"]
        remaining = round(duration / env.task["physics_dt"]) - (
            env.physics_steps - env.task["policy_steps"]
        )
        reward_dt = remaining.clamp(0, env.task["policy_steps"]) * env.task["physics_dt"]
        terms = torch.stack([
            reward_dt * env.task[f"{name}_weight"] * info[name]
            for name in ("coverage", "height", "hold")
        ], dim=-1)
        reconstructed = terms.sum(-1)
        torch.testing.assert_close(reconstructed, reward, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(
            (inner * env.link_weights).sum(-1), info["coverage"], rtol=0, atol=0
        )
        tensors = {
            "depth_m": wp.to_torch(self.depth), "contact_count": wp.to_torch(self.count),
            "accepted_depth_m": wp.to_torch(self.accepted_depth),
            "accepted_min_depth_m": torch.where(
                accepted, wp.to_torch(self.accepted_min_depth), 0.0
            ),
            "accepted_count": wp.to_torch(self.accepted_count),
            "inner": inner, "reward": reward, "reward_terms": terms,
            "reward_dt": reward_dt, "variant": info["variant"],
            "physics_steps": env.physics_steps, "elapsed": env.elapsed,
            "coverage": info["coverage"], "height": info["height"], "hold": info["hold"],
            "success": info["success"], "engaged": info["engaged"], "phase": info["phase"],
            "terminated": terminated, "truncated": truncated,
            "reward_reconstruction_error": (reconstructed - reward).abs(),
        }
        self.rows.append({name: value.detach().cpu().numpy().copy()
                          for name, value in tensors.items()})

    def export(self, output):
        if not self.rows:
            return
        np.savez_compressed(output / "reward_contact_boundaries.npz",
                            **{key: np.stack([r[key] for r in self.rows])
                               for key in self.rows[0]},
                            link_weights=self.env.link_weights.cpu().numpy(),
                            contact_categories=np.array(CONTACT_CATEGORIES),
                            reward_term_names=np.array(["coverage", "height", "hold"]))
