"""Offline, hash-bound convex collision proxies in original source coordinates."""

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .datasets import sha256
from .robot import repository_root

GEOMETRY = ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound")


def proxy_mode(objects):
    mode = objects.get("collision_representation", "single_hull_v1")
    if mode not in ("single_hull_v1", "coacd_v1"):
        raise ValueError("Unknown object collision representation")
    return mode


class CollisionProxies:
    def __init__(self, objects, variants):
        path = Path(objects["collision_proxy_manifest"])
        if not path.is_absolute():
            path = repository_root() / path
        manifest = json.loads(path.read_text())
        if manifest.get("mode") != "coacd_v1" or manifest.get("original_dataset_modified"):
            raise ValueError("Invalid convex collision proxy manifest")
        self.root, self.digest = path.parent, sha256(path)
        entries = {e["object_id"]: e for e in manifest["objects"]}
        self.records = []
        checked = set()
        for variant in variants:
            entry = entries.get(variant.object_id)
            if not entry or entry["source_sha256"] != variant.source_sha256:
                raise ValueError(f"Missing/source-mismatched collision proxy: {variant.object_id}")
            if not entry.get("source_coordinates") or not entry.get("pieces"):
                raise ValueError("Collision pieces must retain source coordinates")
            paths = []
            for piece in entry["pieces"]:
                source = (self.root / piece["file"]).resolve()
                if not source.is_relative_to(self.root.resolve()):
                    raise ValueError("Collision proxy escapes its asset root")
                if source not in checked:
                    if sha256(source) != piece["sha256"]:
                        raise ValueError(f"Collision proxy hash mismatch: {source}")
                    checked.add(source)
                paths.append(source)
            self.records.append(paths)
        self.slots = max(len(p) for p in self.records)

    def add_assets(self, assets, variants):
        self.mesh_names = []
        for index, (variant, paths) in enumerate(zip(variants, self.records, strict=True)):
            names = []
            for piece, path in enumerate(paths):
                name = f"proxy_{index}_{piece}"
                ET.SubElement(
                    assets,
                    "mesh",
                    name=name,
                    file=str(path),
                    inertia="convex",
                    scale=" ".join([str(variant.scale)] * 3),
                )
                names.append(name)
            self.mesh_names.append(names)

    def configure_body(self, body, collision, variant):
        # Variant-dependent inertial axes must not use a compiled simple-body shortcut.
        body.set("simple", "false")
        # Explicit original inertia prevents summing the proxies' overlapping
        # volumes or inferring mass distribution from a convex approximation.
        inertial = body.find("inertial")
        if inertial is not None:
            body.remove(inertial)
        ET.SubElement(
            body,
            "inertial",
            pos=numbers(variant.body["body_ipos"]),
            quat=numbers(variant.body["body_iquat"]),
            mass=str(float(variant.body["body_mass"])),
            diaginertia=numbers(variant.body["body_inertia"]),
        )
        collision.set("mesh", self.mesh_names[0][0])
        collision.set("mass", "0")
        for slot in range(1, self.slots):
            geom = copy.deepcopy(collision)
            geom.set("name", f"object_piece_{slot}")
            # All slots exist and are collision-enabled during compilation.
            # Runtime CPU masks / Warp dataid=-1 remove unused slots entirely.
            geom.set("mesh", self.mesh_names[0][min(slot, len(self.mesh_names[0]) - 1)])
            body.append(geom)

    def bind(self, model, variants):
        self.geoms = (
            model.geom("object_geom").id,
            *(model.geom(f"object_piece_{slot}").id for slot in range(1, self.slots)),
        )
        self.mesh_ids, self.geometry = [], {field: [] for field in GEOMETRY}
        self.support_vertices = []
        for variant, paths, names in zip(variants, self.records, self.mesh_names, strict=True):
            ids = np.full(self.slots, -1, dtype=np.int32)
            ids[: len(names)] = [model.mesh(name).id for name in names]
            self.mesh_ids.append(ids)
            fields = {
                "geom_pos": np.zeros((self.slots, 3)),
                "geom_quat": np.zeros((self.slots, 4)),
                "geom_size": np.zeros((self.slots, 3)),
                "geom_aabb": np.zeros((self.slots, 6)),
                "geom_rbound": np.zeros(self.slots),
            }
            supporting = []
            for slot, mesh in enumerate(ids[: len(names)]):
                va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[va : va + vn].astype(float)
                lower, upper = vertices.min(0), vertices.max(0)
                size = np.maximum(abs(lower), abs(upper))
                fields["geom_pos"][slot] = model.mesh_pos[mesh] - variant.source_center
                fields["geom_quat"][slot] = model.mesh_quat[mesh]
                fields["geom_size"][slot] = size
                fields["geom_aabb"][slot] = np.r_[(lower + upper) / 2, (upper - lower) / 2]
                fields["geom_rbound"][slot] = np.linalg.norm(size)
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, model.mesh_quat[mesh])
                supporting.append(vertices @ rotation.reshape(3, 3).T + fields["geom_pos"][slot])
            self.support_vertices.append(np.vstack(supporting))
            for field, values in fields.items():
                self.geometry[field].append(values)
        self.mesh_ids = np.stack(self.mesh_ids)
        self.geometry = {key: np.stack(values) for key, values in self.geometry.items()}
        for index, variant in enumerate(variants):
            variant.proxy_geometry = {
                "geoms": self.geoms,
                "ids": self.mesh_ids[index],
                "fields": {k: v[index] for k, v in self.geometry.items()},
            }

    def apply_cpu(self, model, variant_index):
        ids = self.mesh_ids[variant_index]
        active = ids >= 0
        for field, values in self.geometry.items():
            getattr(model, field)[list(self.geoms)] = values[variant_index]
        # CPU does not support the Warp per-world missing-mesh convention.
        model.geom_dataid[list(self.geoms)] = np.where(active, ids, ids[0])
        model.geom_contype[list(self.geoms)] = active.astype(np.int32)
        model.geom_conaffinity[list(self.geoms)] = 3 * active.astype(np.int32)
        model.geom_sameframe[list(self.geoms)] = int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)


def numbers(values):
    return " ".join(str(float(value)) for value in values)
