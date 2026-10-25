"""Collision precision must preserve real overlap and reject positive separation."""

import copy
import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")

from mujoco_warp._src.collision_core import Geom  # noqa: E402

from boya_blind_grasp.robot import repository_root  # noqa: E402
from boya_blind_grasp.task import ObjectBank  # noqa: E402
from boya_blind_grasp.warp_collision import precise_gjk  # noqa: E402


@wp.kernel
def classify_mesh_box(
    vertices: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    rotations: wp.array[wp.mat33],
    output: wp.array[int],
):
    i = wp.tid()
    box, mesh = Geom(), Geom()
    box.pos = wp.vec3()
    box.rot = wp.identity(n=3, dtype=float)
    box.size = wp.vec3(0.7, 0.7, 0.3)
    box.index = -1
    box.margin = 0.0
    mesh.pos = positions[i]
    mesh.rot = rotations[i]
    mesh.margin = 0.0
    mesh.vert = vertices
    mesh.vertadr = 0
    mesh.vertnum = 8
    mesh.graphadr = -1
    mesh.index = -1
    result = precise_gjk(35, box, mesh, 6, 7, box.pos, mesh.pos, 0.0)
    output[i] = int(not result.separated and result.dist <= 1e-6 and result.dim >= 2)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_tiny_penetration_and_separation_under_rotations(device):
    if device == "cuda:0" and os.environ.get("BOYA_TEST_CUDA") != "1":
        pytest.skip("Physical CUDA check")
    import mujoco

    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    rng = np.random.default_rng(93)
    vertices = np.array(
        [[x, y, z] for x in (-0.025, 0.025) for y in (-0.025, 0.025) for z in (-0.025, 0.025)]
    )
    # A synthetic scanned solid with non-coplanar neighboring faces.
    vertices += rng.normal(0, 5e-5, vertices.shape)
    vertices = vertices.astype(np.float32)
    clearance = np.tile([-0.001, -0.0001, -0.00001, 0.00001, 0.0001, 0.001], 16)
    rotations = np.empty((len(clearance), 3, 3), dtype=np.float32)
    positions = np.empty((len(clearance), 3), dtype=np.float32)
    for i, gap in enumerate(clearance):
        quaternion, matrix = np.empty(4), np.empty(9)
        euler = rng.uniform([-0.15, -0.15, -np.pi], [0.15, 0.15, np.pi])
        mujoco.mju_euler2Quat(quaternion, euler, "xyz")
        mujoco.mju_quat2Mat(matrix, quaternion)
        rotations[i] = matrix.reshape(3, 3)
        bottom = (vertices.astype(np.float64) @ rotations[i].astype(np.float64).T)[:, 2].min()
        positions[i] = [*rng.uniform(-0.3, 0.3, 2), 0.3 - bottom + gap]
    output = wp.zeros(len(clearance), dtype=int, device=device)
    wp.launch(
        classify_mesh_box,
        dim=len(clearance),
        device=device,
        inputs=[
            wp.array(vertices, dtype=wp.vec3, device=device),
            wp.array(positions, dtype=wp.vec3, device=device),
            wp.array(rotations, dtype=wp.mat33, device=device),
            output,
        ],
    )
    np.testing.assert_array_equal(output.numpy(), clearance < 0)


def test_legacy_kernel_metadata_and_fingerprint_preserved(object_bank, tmp_path):
    config = copy.deepcopy(object_bank.config)
    config["simulation"].pop("warp_collision_kernel", None)
    missing = ObjectBank(tmp_path, config)
    config["simulation"]["warp_collision_kernel"] = "legacy"
    explicit = ObjectBank(tmp_path, config)
    assert missing.metadata == explicit.metadata
    assert missing.fingerprint == explicit.fingerprint
    config["simulation"]["warp_collision_kernel"] = "support_v1"
    fixed = ObjectBank(tmp_path, config)
    assert fixed.metadata["warp_collision_kernel"] == "support_v1"
    assert fixed.fingerprint != explicit.fingerprint
