import mujoco
import numpy as np
import pytest

pytest.importorskip("coal")

from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit  # noqa: E402


def boxes_mesh(name, boxes):
    cube = np.array(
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
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    vertices = np.concatenate([cube * half + center for center, half in boxes])
    triangles = np.concatenate([faces + 8 * i for i in range(len(boxes))])
    return (
        f'<mesh name="{name}" vertex="'
        + " ".join(map(str, vertices.ravel()))
        + '" face="'
        + " ".join(map(str, triangles.ravel()))
        + '"/>'
    )


@pytest.fixture
def concave_audit():
    # Three closed boxes make a U with an empty cavity; its convex hull fills it.
    u = boxes_mesh(
        "u",
        [
            ([-0.8, 0.4, 0], [0.2, 0.8, 0.2]),
            ([0.8, 0.4, 0], [0.2, 0.8, 0.2]),
            ([0, -0.4, 0], [0.6, 0.2, 0.2]),
        ],
    )
    probe = boxes_mesh("probe", [([0, 0, 0], [0.1, 0.1, 0.1])])
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><asset>" + u + probe + "</asset><worldbody>"
        '<geom name="u" type="mesh" mesh="u"/><body pos="0 .5 0"><freejoint/>'
        '<geom name="probe" type="mesh" mesh="probe" mass="1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, TriangleSurfaceAudit(model, data)


def test_triangle_check_preserves_concavity_and_updates_pose(concave_audit):
    model, data, checker = concave_audit
    a, b = model.geom("u").id, model.geom("probe").id
    assert mujoco.mj_geomDistance(model, data, a, b, 10, None) < -0.01
    assert not checker.intersects(a, b)  # Probe is in the empty cavity.
    data.qpos[0] = 0.55  # Cross the inner wall's actual triangle surface.
    mujoco.mj_forward(model, data)
    assert checker.intersects(a, b)
    data.qpos[0] = 2
    mujoco.mj_forward(model, data)
    assert not checker.intersects(a, b)


def test_negative_surface_query_does_not_establish_no_solid_overlap(concave_audit):
    model, data, checker = concave_audit
    a, b = model.geom("u").id, model.geom("probe").id
    data.qpos[0] = 0.8  # Fully contained inside a solid bar; no surface crossing.
    mujoco.mj_forward(model, data)
    assert mujoco.mj_geomDistance(model, data, a, b, 10, None) < -0.01
    assert not checker.intersects(a, b)
