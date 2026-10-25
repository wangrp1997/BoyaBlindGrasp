"""Boya volar surface adaptation using the original CAD triangles.

The paper does not publish its inner-surface masks. These anatomical directions
are explicit Boya choices. Contacts must be near actual CAD and have compatible
surface normals; collision hull bridges and the back of the hand earn no coverage.
"""

from dataclasses import dataclass

import mujoco
import numpy as np


def coverage_contact_mode(task):
    mode = task.get("coverage_contact_mode", "hand_midpoint_v1")
    if mode not in ("hand_midpoint_v1", "dual_surface_witness_v1"):
        raise ValueError("Unknown coverage contact mode")
    return mode


@dataclass
class Surface:
    geom: int
    body: int
    vertices: np.ndarray
    faces: np.ndarray
    volar_axis: np.ndarray


def nearest_triangle(point, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    normal = np.cross(ab, ac)
    lengths = np.linalg.norm(normal, axis=1)
    normals = normal / np.maximum(lengths[:, None], 1e-15)
    d00, d01, d11 = (np.einsum("ij,ij->i", x, y) for x, y in ((ab, ab), (ab, ac), (ac, ac)))
    d20, d21 = (np.einsum("ij,ij->i", ap, x) for x in (ab, ac))
    denom = np.maximum(d00 * d11 - d01**2, 1e-30)
    u, v = (d11 * d20 - d01 * d21) / denom, (d00 * d21 - d01 * d20) / denom
    signed = np.einsum("ij,ij->i", ap, normals)
    distances = np.where((u >= 0) & (v >= 0) & (u + v <= 1), signed**2, np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.einsum("ij,ij->i", point - start, edge)
        t /= np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-30)
        closest = start + np.clip(t, 0, 1)[:, None] * edge
        distances = np.minimum(distances, np.sum((closest - point) ** 2, axis=1))
    distances[lengths < 1e-15] = np.inf
    best = int(np.argmin(distances))
    return float(np.sqrt(distances[best])), normals[best]


class InnerSurfaces:
    def __init__(self, model, neutral_data, index, tolerance=0.002, normal_cosine=0.5,
                 contact_mode="hand_midpoint_v1", *, object_surface_geoms=None):
        self.tolerance, self.normal_cosine = tolerance, normal_cosine
        self.contact_mode = coverage_contact_mode({"coverage_contact_mode": contact_mode})
        self.object_triangles = {}
        self.object_surface_geoms = object_surface_geoms or {}
        self.surfaces = {}
        palm_rotation = neutral_data.site_xmat[index.palm_site].reshape(3, 3)
        palm_position = neutral_data.site_xpos[index.palm_site]
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if body not in index.contact_bodies or not model.geom_contype[geom]:
                continue
            mesh = int(model.geom_dataid[geom])
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
                raise ValueError("Boya inner surfaces require original CAD mesh geoms")
            va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            vertices = model.mesh_vert[va : va + vn].astype(float)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            vertices = vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom]
            body_rotation = neutral_data.xmat[body].reshape(3, 3)
            if model.body(body).name.startswith("th"):
                center = neutral_data.xpos[body] + body_rotation @ vertices.mean(axis=0)
                axis_world = palm_position + palm_rotation @ [0, 0.035, 0.11] - center
            else:
                axis_world = palm_rotation[:, 1]
            axis = body_rotation.T @ axis_world
            axis /= np.linalg.norm(axis)
            self.surfaces[geom] = Surface(
                geom, body, vertices, model.mesh_face[fa : fa + fn].copy(), axis
            )

    def contains(self, data, geom, position, outward_normal):
        surface = self.surfaces.get(int(geom))
        if surface is None:
            return False
        rotation = data.xmat[surface.body].reshape(3, 3)
        normal = rotation.T @ np.asarray(outward_normal)
        if normal @ surface.volar_axis < self.normal_cosine:
            return False
        point = rotation.T @ (np.asarray(position) - data.xpos[surface.body])
        distance, cad_normal = nearest_triangle(point, surface.vertices[surface.faces])
        return distance <= self.tolerance and abs(float(cad_normal @ normal)) >= self.normal_cosine

    def object_contains(self, model, data, geom, position, outward_normal):
        """Use the currently selected original mesh, not its compiled convex hull."""
        geom = self.object_surface_geoms.get(int(geom), int(geom))
        mesh = int(model.geom_dataid[geom])
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            return False
        if mesh not in self.object_triangles:
            va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            vertices = model.mesh_vert[va:va + vn].astype(float)
            self.object_triangles[mesh] = vertices[model.mesh_face[fa:fa + fn]]
        rotation = data.geom_xmat[geom].reshape(3, 3).T
        point = rotation @ (np.asarray(position) - data.geom_xpos[geom])
        normal = rotation @ np.asarray(outward_normal)
        distance, cad_normal = nearest_triangle(point, self.object_triangles[mesh])
        return distance <= self.tolerance and abs(float(cad_normal @ normal)) >= self.normal_cosine

    def contacts(self, model, data, index):
        lookup = {body: i for i, body in enumerate(index.contact_bodies)}
        any_contact = np.zeros(len(lookup), dtype=np.float32)
        inner_contact = np.zeros_like(any_contact)
        for contact in data.contact:
            if contact.dist > 0:
                continue
            ga, gb = int(contact.geom1), int(contact.geom2)
            a, b = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
            for geom, hand, other, sign in ((ga, a, b, 1), (gb, b, a, -1)):
                if hand in lookup and other not in lookup:
                    any_contact[lookup[hand]] = 1
                    if other == index.object_body:
                        normal = sign * contact.frame[:3]
                        hand_point = contact.pos
                        if self.contact_mode == "dual_surface_witness_v1":
                            hand_point = contact.pos - 0.5 * contact.dist * normal
                            object_point = contact.pos + 0.5 * contact.dist * normal
                            other_geom = gb if geom == ga else ga
                            if not self.object_contains(model, data, other_geom,
                                                        object_point, -normal):
                                continue
                        if self.contains(data, geom, hand_point, normal):
                            inner_contact[lookup[hand]] = 1
        return any_contact, inner_contact
