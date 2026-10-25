import hashlib
import json
import os

import pytest

from boya_blind_grasp.task import ObjectBank, load_config


@pytest.fixture
def object_bank(tmp_path):
    """Small synthetic asset with known mass scaling; never presented as YCB data."""
    mesh = tmp_path / "ycb/models/test_cube/google_16k/textured.obj"
    mesh.parent.mkdir(parents=True)
    vertices = [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ]
    faces = [
        (1, 3, 2),
        (1, 4, 3),
        (5, 6, 7),
        (5, 7, 8),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 4, 8),
        (3, 8, 7),
        (4, 1, 5),
        (4, 5, 8),
    ]
    text = "".join(
        f"v {x * 0.025 + 0.13} {y * 0.025 + 0.02} {z * 0.025 - 0.04}\n" for x, y, z in vertices
    )
    text += "".join(f"f {a} {b} {c}\n" for a, b, c in faces)
    mesh.write_text(text)
    digest = hashlib.sha256(mesh.read_bytes()).hexdigest()
    (tmp_path / "ycb/manifest.json").write_text(
        json.dumps(
            {
                "dataset": "synthetic unit-test fixture; not downloaded YCB",
                "objects": [
                    {
                        "id": "test_cube",
                        "mesh": str(mesh.relative_to(tmp_path / "ycb")),
                        "mesh_sha256": digest,
                        "files_sha256": {},
                    }
                ],
            }
        )
    )
    config = load_config()
    # Keep the existing regression coverage on its historical velocity gate.
    # Pose-window behavior is exercised explicitly in test_reset_settling.py.
    config["task"]["settle_mode"] = "stationary_v1"
    kernel = os.environ.get("BOYA_TEST_COLLISION_KERNEL")
    if kernel is not None:
        if kernel not in ("legacy", "support_v1"):
            raise ValueError("Unknown test collision kernel")
        config["simulation"]["warp_collision_kernel"] = kernel
    config["objects"]["scales"] = [1.0, 0.8]
    return ObjectBank(tmp_path, config)
