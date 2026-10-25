import copy
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def box(path, center, half):
    vertices = (
        np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        * half
        + center
    )
    faces = np.array(
        [
            [1, 3, 2],
            [1, 4, 3],
            [5, 6, 7],
            [5, 7, 8],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 4, 8],
            [3, 8, 7],
            [4, 1, 5],
            [4, 5, 8],
        ]
    )
    path.write_text(
        "".join("v " + " ".join(map(str, p)) + "\n" for p in vertices)
        + "".join("f " + " ".join(map(str, f)) + "\n" for f in faces)
    )
    return vertices, faces


@pytest.fixture
def proxy_bank(object_bank, tmp_path):
    root = tmp_path / "proxies"
    root.mkdir()
    parts = []
    all_v, all_f = [], []
    for i, (center, half) in enumerate(
        [
            ([-0.02, 0, 0.03], [0.005, 0.005, 0.02]),
            ([0.02, 0, 0.03], [0.005, 0.005, 0.02]),
            ([0, 0, 0.005], [0.025, 0.005, 0.005]),
        ]
    ):
        path = root / f"piece{i}.obj"
        v, f = box(path, center, half)
        all_v.append(v)
        all_f.append(f + 8 * i)
        parts.append({"file": path.name, "sha256": sha256(path)})
    source = tmp_path / "ycb/models/u.obj"
    source.write_text(
        "".join("v " + " ".join(map(str, p)) + "\n" for p in np.vstack(all_v))
        + "".join("f " + " ".join(map(str, f)) + "\n" for f in np.vstack(all_f))
    )
    manifest_path = tmp_path / "ycb/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cube = manifest["objects"][0]
    manifest["objects"].append(
        {"id": "test_u", "mesh": "models/u.obj", "mesh_sha256": sha256(source), "files_sha256": {}}
    )
    manifest_path.write_text(json.dumps(manifest))
    cube_proxy = root / "cube.obj"
    cube_proxy.write_bytes((tmp_path / "ycb" / cube["mesh"]).read_bytes())
    proxy_path = root / "manifest.json"
    proxy_path.write_text(
        json.dumps(
            {
                "mode": "coacd_v1",
                "original_dataset_modified": False,
                "objects": [
                    {
                        "object_id": "test_u",
                        "source_sha256": sha256(source),
                        "source_coordinates": True,
                        "pieces": parts,
                    },
                    {
                        "object_id": "test_cube",
                        "source_sha256": cube["mesh_sha256"],
                        "source_coordinates": True,
                        "pieces": [{"file": cube_proxy.name, "sha256": sha256(cube_proxy)}],
                    },
                ],
            }
        )
    )
    config = copy.deepcopy(object_bank.config)
    config["objects"].update(
        collision_representation="coacd_v1", collision_proxy_manifest=str(proxy_path), scales=[1.0]
    )
    config["task"].update(
        settle_mode="fixed", settle_seconds=0.0, coverage_contact_mode="dual_surface_witness_v1"
    )
    return ObjectBank(tmp_path, config, object_ids=["test_cube", "test_u"])


def test_proxy_preserves_mass_visual_and_disables_padding(proxy_bank, tmp_path):
    config = copy.deepcopy(proxy_bank.config)
    config["objects"].pop("collision_representation")
    config["objects"].pop("collision_proxy_manifest")
    old = ObjectBank(tmp_path, config, object_ids=["test_cube", "test_u"])
    assert proxy_bank.fingerprint != old.fingerprint
    for previous, current in zip(old.variants, proxy_bank.variants, strict=True):
        for name in previous.body:
            np.testing.assert_array_equal(previous.body[name], current.body[name])
        np.testing.assert_array_equal(previous.vertices, current.vertices)
    env = PaperTaskEnv(proxy_bank, evaluation=True)
    for variant, count in [(0, 1), (1, 3), (0, 1)]:
        env.reset(variant=variant, randomize=False)
        active = env.model.geom_contype[list(proxy_bank.proxies.geoms)] > 0
        assert active.sum() == count
        assert env.model.geom_dataid[proxy_bank.object_geoms[1]] == env.variant.mesh_id
    path = Path(proxy_bank.config["objects"]["collision_proxy_manifest"])
    piece = path.parent / "piece0.obj"
    piece.write_text(piece.read_text() + "# tamper\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        ObjectBank(tmp_path, proxy_bank.config, object_ids=["test_u"])


def test_concave_gap_remains_open_in_collision_geometry(proxy_bank, tmp_path):
    results = []
    for mode in ("single_hull_v1", "coacd_v1"):
        config = copy.deepcopy(proxy_bank.config)
        config["objects"]["collision_representation"] = mode
        bank = ObjectBank(tmp_path, config, object_ids=["test_u"])
        path = tmp_path / f"{mode}.xml"
        mujoco.mj_saveLastXML(str(path), bank.model)
        spec = mujoco.MjSpec.from_file(str(path))
        center = bank.variants[0].source_center
        spec.worldbody.add_geom(
            name="gap_probe",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.001, 0, 0],
            pos=np.array([2, 2, 2.035]) - center,
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        address = bank.index.object_qpos
        data.qpos[address : address + 7] = [2, 2, 2, 1, 0, 0, 0]
        mujoco.mj_fwdPosition(model, data)
        original = bank.proxies.geoms if bank.proxies else [bank.object_geoms[0]]
        geoms = [model.geom(bank.model.geom(g).name).id for g in original]
        distance = min(
            mujoco.mj_geomDistance(model, data, g, model.geom("gap_probe").id, 0.1, None)
            for g in geoms
        )
        results.append(distance)
    assert results[0] < -0.004  # The single hull fills the source's open gap.
    assert results[1] > 0.01  # The three original solids leave the gap clear.


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
@pytest.mark.parametrize("worlds", [1, 2])
def test_native_missing_mesh_filter_and_partial_reset(proxy_bank, worlds):
    import torch

    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(proxy_bank, worlds=worlds, evaluation=True, capture_physics=False)
    env.reset(variant=[0] * worlds, randomize=False)
    ids = env.physics.model.geom_dataid.numpy()
    assert (ids[:, list(proxy_bank.proxies.geoms)[1:]] == -1).all()
    q = env.qpos.clone()
    mask = torch.zeros(worlds, device=env.device, dtype=torch.bool)
    mask[-1] = True
    env.reset(mask=mask, variant=[1] * worlds, randomize=False)
    if worlds > 1:
        torch.testing.assert_close(env.qpos[0], q[0], rtol=0, atol=0)
    for world in range(worlds):
        model, _ = env.snapshot(world)
        assert int((model.geom_contype[list(proxy_bank.proxies.geoms)] > 0).sum()) == (
            3 if world == worlds - 1 else 1
        )
    env.step(
        torch.tensor(np.tile(np.r_[env.reference.open_pose, 0.0], (worlds, 1)), device=env.device)
    )
    n = int(env.physics.data.nacon.numpy()[0])
    c = env.physics.data.contact
    ids = env.physics.model.geom_dataid.numpy()
    for world, geoms in zip(c.worldid.numpy()[:n], c.geom.numpy()[:n], strict=True):
        mesh_geoms = geoms[proxy_bank.model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_MESH]
        assert (ids[world, mesh_geoms] >= 0).all()


def test_proxy_spawn_uses_collision_union_lowest_without_changing_source(proxy_bank, tmp_path):
    path = Path(proxy_bank.config["objects"]["collision_proxy_manifest"])
    manifest = json.loads(path.read_text())
    item = next(row for row in manifest["objects"] if row["object_id"] == "test_u")
    piece = path.parent / "extended_lower_piece.obj"
    item["pieces"][2]["file"] = piece.name
    box(piece, np.array([0, 0, -0.005]), np.array([0.025, 0.005, 0.005]))
    item["pieces"][2]["sha256"] = sha256(piece)
    path.write_text(json.dumps(manifest))
    bank = ObjectBank(tmp_path, proxy_bank.config, object_ids=["test_u"])
    env = PaperTaskEnv(bank, evaluation=True)
    table = env.model.geom("table")
    top = table.pos[2] + table.size[2]
    bottom = bank.proxies.support_vertices[0][:, 2].min() + env.data.qpos[-7 + 2]
    assert bottom == pytest.approx(top + env.task["spawn_clearance"], abs=1e-8)
    visual_bottom = bank.variants[0].vertices[:, 2].min() + env.data.qpos[-7 + 2]
    assert visual_bottom > top + 0.009
    np.testing.assert_array_equal(bank.variants[0].vertices, proxy_bank.variants[1].vertices)


def test_proxy_checkpoint_rejects_changed_spawn_and_geometry_even_if_assets_relaxed(
    proxy_bank, tmp_path
):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    env = CPUVectorTask(proxy_bank, worlds=1)
    trainer = TeacherPPO(env, allow_no_prior=True)
    path = tmp_path / "proxy_checkpoint.pt"
    trainer.save(path)
    load_checkpoint(path, env)
    env.bank.metadata["collision_spawn"] = "different"
    with pytest.raises(ValueError, match="collision spawn"):
        load_checkpoint(path, env, require_same_assets=False)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_each_piece_queries_original_visual_cad(proxy_bank):
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(proxy_bank, worlds=1, evaluation=True, capture_physics=False)
    env.reset(variant=[1], randomize=False)
    model, data = env.snapshot(0)
    source_geom = proxy_bank.object_geoms[1]
    mesh = int(model.geom_dataid[source_geom])
    face = model.mesh_face[model.mesh_faceadr[mesh]]
    triangle = model.mesh_vert[model.mesh_vertadr[mesh] + face].astype(float)
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    normal /= np.linalg.norm(normal)
    rotation = data.geom_xmat[source_geom].reshape(3, 3)
    point = data.geom_xpos[source_geom] + rotation @ triangle.mean(0)
    normal = rotation @ normal
    lookup = env.contacts.object_surface_geom.numpy()
    assert env.contacts.object_mesh_ids.numpy()[mesh] != 0
    for piece in proxy_bank.proxies.geoms:
        assert lookup[piece] == source_geom
        assert env.reference.surfaces.object_contains(model, data, piece, point, normal)
        assert not env.reference.surfaces.object_contains(
            model, data, piece, point + 0.5 * normal, normal
        )
