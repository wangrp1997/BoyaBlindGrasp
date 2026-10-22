"""Independent triangle-surface checks for MuJoCo mesh contact diagnostics.

Uses original compiled mesh faces, not convex hulls. A positive query establishes
surface intersection. A negative query does not rule out complete containment,
nor does a triangle intersection provide a solid penetration depth. This module
never changes simulation contacts, exclusion pairs or training rewards.
"""

import mujoco
import numpy as np


class TriangleSurfaceAudit:
    def __init__(self, model, data):
        import coal

        self.coal, self.model, self.data = coal, model, data
        self.meshes = {}

    def _mesh(self, geom):
        if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("Triangle audit requires mesh geoms")
        mesh = int(self.model.geom_dataid[geom])
        if mesh not in self.meshes:
            va, vn = int(self.model.mesh_vertadr[mesh]), int(self.model.mesh_vertnum[mesh])
            fa, fn = int(self.model.mesh_faceadr[mesh]), int(self.model.mesh_facenum[mesh])
            vertices = self.coal.StdVec_Vec3s()
            triangles = self.coal.StdVec_Triangle()
            for vertex in self.model.mesh_vert[va : va + vn]:
                vertices.append(np.asarray(vertex, dtype=float))
            for face in self.model.mesh_face[fa : fa + fn]:
                triangles.append(self.coal.Triangle(*[int(index) for index in face]))
            bvh = self.coal.BVHModelOBBRSS()
            bvh.beginModel(fn, vn)
            bvh.addSubModel(vertices, triangles)
            bvh.endModel()
            self.meshes[mesh] = bvh
        return self.meshes[mesh]

    def intersects(self, geom_a, geom_b):
        mesh_a, mesh_b = self._mesh(geom_a), self._mesh(geom_b)
        transforms = [
            self.coal.Transform3s(
                self.data.geom_xmat[geom].reshape(3, 3), self.data.geom_xpos[geom]
            )
            for geom in (geom_a, geom_b)
        ]
        request = self.coal.CollisionRequest()
        request.enable_contact = True
        request.num_max_contacts = 1
        result = self.coal.CollisionResult()
        self.coal.collide(mesh_a, transforms[0], mesh_b, transforms[1], request, result)
        return bool(result.isCollision())

    def worst_hand_pair(self, hand_bodies, *, minimum_depth=0.002):
        """Check the deepest eligible MuJoCo pair, not all possible hand pairs."""
        contacts = []
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            bodies = [int(self.model.geom_bodyid[geom]) for geom in (a, b)]
            if all(body in hand_bodies for body in bodies) and contact.dist < -minimum_depth:
                contacts.append((float(contact.dist), a, b, bodies))
        if not contacts:
            return None
        depth, a, b, bodies = min(contacts)
        return {
            "pair": [self.model.body(body).name for body in bodies],
            "mujoco_hull_depth_m": -depth,
            "triangle_surface_intersection": self.intersects(a, b),
        }
