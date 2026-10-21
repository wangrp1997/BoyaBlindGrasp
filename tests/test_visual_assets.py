"""Guard against showing collision hulls or losing the Boya forearm again."""

import json
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.env import BlindGraspEnv
from boya_blind_grasp.robot import repository_root


def test_all_ur_links_have_official_visual_surfaces_and_unchanged_mass():
    root = repository_root()
    env = BlindGraspEnv()
    manifest = json.loads((root / "assets/manifest.json").read_text())
    links = ET.parse(root / "assets/sources/ur16e_boya.urdf").getroot()
    converted = manifest["visual_conversion"]
    assert len({p["link"] for p in converted}) == 7
    for part in converted:
        link = links.find(f"link[@name='{part['link']}']")
        expected = float(link.find("inertial/mass").get("value"))
        assert env.model.body(part["link"]).mass[0] == pytest.approx(expected)
        assert part["triangles"] > 0
        assert (root / "assets" / part["file"]).is_file()
    for geom in range(env.model.ngeom):
        name = env.model.geom(geom).name
        if name.startswith(("visual_", "boya_visual_")):
            assert env.model.geom_group[geom] == 1
            assert env.model.geom_contype[geom] == env.model.geom_conaffinity[geom] == 0
        if name.startswith(("collision_", "boya_collision_")):
            assert env.model.geom_group[geom] == 3
            assert env.model.geom_contype[geom] != 0


def test_explicit_flange_mount_matches_canondex_collapsed_transform():
    env = BlindGraspEnv()
    model, data = env.model, env.data
    for child, parent in (("flange", "wrist_3_link"), ("tool0", "flange"), ("fabase", "tool0")):
        assert model.body_parentid[model.body(child).id] == model.body(parent).id
    # Check more than home: the fixed transform must hold throughout UR motion.
    for offset in (0, 0.13, -0.17):
        data.qpos[env.index.palm_qpos[:6]] += offset
        mujoco.mj_forward(model, data)
        wrist, forearm = model.body("wrist_3_link").id, model.body("fabase").id
        a, b = data.xmat[wrist].reshape(3, 3), data.xmat[forearm].reshape(3, 3)
        np.testing.assert_allclose(a.T @ b, np.diag([-1, -1, 1]), atol=1e-12)
        np.testing.assert_allclose(data.xpos[wrist], data.xpos[forearm], atol=1e-12)


def test_forearm_uses_complete_cad_not_planning_cylinder():
    root = repository_root()
    blob = (root / "assets/meshes/boya/fabase.STL").read_bytes()
    count = struct.unpack_from("<I", blob, 80)[0]
    triangles = np.ndarray(
        (count,),
        dtype=np.dtype([("normal", "<f4", 3), ("vertex", "<f4", (3, 3)), ("attribute", "<u2")]),
        buffer=blob,
        offset=84,
    )["vertex"].reshape(-1, 3)
    np.testing.assert_allclose(
        np.ptp(triangles, axis=0), [0.10984833, 0.09247532, 0.218], atol=1e-7
    )
    env = BlindGraspEnv()
    body = env.model.body("fabase").id
    visible = np.flatnonzero((env.model.geom_bodyid == body) & (env.model.geom_group == 1))
    assert len(visible) == 1
    assert env.model.geom_type[visible[0]] == mujoco.mjtGeom.mjGEOM_MESH
    assert np.all(env.model.geom_rgba[visible[0], :3] > 0)


def test_square_workspace_centers_mount_across_table_width():
    env = BlindGraspEnv()
    table = env.model.geom("table").id
    np.testing.assert_allclose(env.model.geom_size[table], [0.7, 0.7, 0.3])
    np.testing.assert_allclose(env.model.geom_pos[table], [-0.1, 0.15, 0.3])
    np.testing.assert_allclose(env.data.xpos[env.model.body("base_link").id], [-0.6, 0.15, 0.6])
    base_y = env.data.xpos[env.model.body("base_link").id, 1]
    assert base_y == pytest.approx(env.model.geom_pos[table, 1])
    assert env.model.geom_pos[table, 2] + env.model.geom_size[table, 2] == pytest.approx(0.6)
    assert env.config.spawn[2] - env.model.geom_size[env.model.geom("object_geom").id, 2] >= 0.6
    assert not any(c.dist < -1e-5 for c in env.data.contact)
