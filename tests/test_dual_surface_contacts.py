"""Both sides must lie on real CAD, while legitimate deep contacts remain contacts."""

import copy
import os

import mujoco
import numpy as np
import pytest

from boya_blind_grasp.surfaces import coverage_contact_mode
from boya_blind_grasp.task import ObjectBank


def test_coverage_mode_changes_identity_without_changing_physical_assets(object_bank, tmp_path):
    assert coverage_contact_mode({}) == "hand_midpoint_v1"
    config = copy.deepcopy(object_bank.config)
    config["task"]["coverage_contact_mode"] = "dual_surface_witness_v1"
    new = ObjectBank(tmp_path, config)
    assert new.fingerprint != object_bank.fingerprint
    assert "coverage_contact_mode" not in object_bank.metadata
    assert new.metadata["coverage_contact_mode"] == "dual_surface_witness_v1"
    for name in ("body_mass", "body_inertia", "jnt_range", "eq_data", "eq_solref",
                 "actuator_gainprm", "actuator_biasprm", "geom_solref", "geom_solimp"):
        np.testing.assert_array_equal(getattr(new.model, name), getattr(object_bank.model, name))
    with pytest.raises(ValueError, match="coverage contact mode"):
        coverage_contact_mode({"coverage_contact_mode": "guess"})


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
def test_dual_surface_cpu_gpu_reject_phantom_contacts_and_follow_each_world_mesh(
    object_bank, tmp_path
):
    import warp as wp

    from boya_blind_grasp.device_contacts import dual_contact_links
    from boya_blind_grasp.warp_task import WarpTask

    config = copy.deepcopy(object_bank.config)
    config["task"]["coverage_contact_mode"] = "dual_surface_witness_v1"
    bank = ObjectBank(tmp_path, config)
    env = WarpTask(bank, worlds=2, evaluation=True, capture_physics=False)
    env.reset(variant=[0, 1], randomize=False)
    surface = next(s for s in env.reference.surfaces.surfaces.values()
                   if env.reference.model.body(s.body).name == "palm")
    triangles = surface.vertices[surface.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    face = int(np.argmax(normals @ surface.volar_axis))
    device, contact = env.physics.device, env.contacts
    link = list(env.index.contact_bodies).index(surface.body)
    obj = bank.object_geoms[0]
    initial = env.qpos.clone()
    # Different scales require different original object meshes on the two worlds.
    cases = [("valid", -0.001, 1), ("deep_valid", -0.012, 1),
             ("object_gap", -0.001, 0), ("object_normal", -0.001, 0),
             ("back", -0.001, 0), ("table", -0.001, 0),
             ("separated", 0.001, 0)]
    for reverse in (False, True):
        for kind, distance, expected in cases:
            env.qpos.copy_(initial)
            positions, frames, geoms = [], [], []
            for world in range(2):
                rotation_hand = env.physics.data.xmat.numpy()[world, surface.body]
                position_hand = env.physics.data.xpos.numpy()[world, surface.body]
                point = position_hand + rotation_hand @ triangles[face].mean(0)
                normal = rotation_hand @ normals[face]
                z = -normal
                tangent = np.array([1.0, 0, 0])
                if abs(tangent @ z) > 0.9:
                    tangent = np.array([0.0, 1, 0])
                x = np.cross(tangent, z)
                x /= np.linalg.norm(x)
                y = np.cross(z, x)
                rotation = np.column_stack((x, y, z))
                if kind == "object_normal":
                    rotation = np.column_stack((y, z, x))
                half = 0.025 * bank.variants[world].scale
                center = point + distance * normal - rotation @ [0, 0, half]
                if kind == "object_gap":
                    center += 0.010 * normal
                quaternion = np.empty(4)
                mujoco.mju_mat2Quat(quaternion, rotation.ravel())
                address = env.index.object_qpos
                env.qpos[world, address:address + 7] = env.tensor(np.r_[center, quaternion])
                frame = np.eye(3, dtype=np.float32)
                frame[0] = -normal if kind == "back" else normal
                pair = [surface.geom, obj]
                if kind == "table":
                    pair[1] = env.reference.model.geom("table").id
                if reverse:
                    pair.reverse()
                    frame[0] *= -1
                positions.append(point + 0.5 * distance * normal)
                frames.append(frame)
                geoms.append(pair)
            env.physics.mw.forward(env.physics.model, env.physics.data)
            contact.any.zero_()
            contact.inner.zero_()
            wp.launch(dual_contact_links, dim=2, device=device, inputs=[
                wp.array([2], dtype=int, device=device),
                wp.array([0, 1], dtype=int, device=device),
                wp.array([distance, distance], dtype=float, device=device),
                wp.array(geoms, dtype=wp.vec2i, device=device),
                wp.array(positions, dtype=wp.vec3, device=device),
                wp.array(frames, dtype=wp.mat33, device=device),
                env.physics.model.geom_bodyid, contact.body_link,
                env.physics.data.xpos, env.physics.data.xmat, contact.mesh_ids, contact.axes,
                env.index.object_body, 0.002, 0.5, *contact.object_inputs(),
                contact.any, contact.inner,
            ])
            actual = contact.inner.numpy()
            assert actual[:, link].tolist() == [expected, expected], (kind, reverse)
            for world in range(2):
                model, data = env.snapshot(world)
                # A variant swap can invalidate the compiled CPU geom fast path.
                model.geom_sameframe[list(bank.object_geoms)] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
                mujoco.mj_forward(model, data)
                data.ncon = 0
                cpu_contact = mujoco.MjContact()
                cpu_contact.geom = geoms[world]
                cpu_contact.geom1, cpu_contact.geom2 = geoms[world]
                cpu_contact.pos, cpu_contact.frame = positions[world], frames[world].ravel()
                cpu_contact.dist = distance
                assert mujoco.mj_addContact(model, data, cpu_contact) == 0
                _, inner = env.reference.surfaces.contacts(model, data, env.index)
                np.testing.assert_array_equal(inner, actual[world])
