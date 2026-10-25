"""Verify audit attribution against the original CAD filter, including deep contacts."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1",
                                reason="Set BOYA_TEST_CUDA=1 for CUDA contact audit")


def test_reward_audit_attributes_accepted_depth_and_rejects_table_self_back_contacts(object_bank):
    import warp as wp

    from boya_blind_grasp.device_contacts import contact_links
    from boya_blind_grasp.reward_audit import audit_contacts
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, evaluation=True, capture_physics=False)
    surface = next(s for s in env.reference.surfaces.surfaces.values()
                   if env.reference.model.body(s.body).name == "palm")
    triangles = surface.vertices[surface.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    face = int(np.argmax(normals @ surface.volar_axis))
    rotation = env.reference.data.xmat[surface.body].reshape(3, 3)
    point = env.reference.data.xpos[surface.body] + rotation @ triangles[face].mean(axis=0)
    normal = rotation @ normals[face]
    other_hand = next(s.geom for s in env.reference.surfaces.surfaces.values()
                      if s.body != surface.body)
    obj, table = env.bank.object_geoms[0], env.reference.model.geom("table").id
    # The deeper invalid contacts must never replace the depth of a valid CAD contact.
    cases = [
        (surface.geom, obj, point, normal, -0.012, 2, True),
        (surface.geom, obj, point, -normal, -0.030, 2, False),
        (surface.geom, obj, point + normal * 0.02, normal, -0.040, 2, False),
        (surface.geom, table, point, normal, -0.050, 1, False),
        (surface.geom, other_hand, point, normal, -0.060, 3, False),
        (obj, table, point, normal, -0.070, 0, False),
        (obj, surface.geom, point, -normal, -0.013, 2, True),
        (surface.geom, obj, point, normal, 0.001, -1, False),
    ]
    device, original, physics = env.physics.device, env.contacts, env.physics
    depth = wp.zeros((2, 4), dtype=float, device=device)
    count_out = wp.zeros((2, 4), dtype=int, device=device)
    accepted_depth = wp.zeros_like(original.inner)
    accepted_min_depth = wp.full(original.inner.shape, float("inf"), dtype=float, device=device)
    accepted_count = wp.zeros(original.inner.shape, dtype=int, device=device)
    count = wp.array([1], dtype=int, device=device)
    world = wp.array([0], dtype=int, device=device)
    link = list(env.index.contact_bodies).index(surface.body)
    for ga, gb, position, direction, distance, category, accepted in cases:
        frame = np.eye(3, dtype=np.float32)
        frame[0] = direction
        inputs = [count, world, wp.array([distance], dtype=float, device=device),
                  wp.array([[ga, gb]], dtype=wp.vec2i, device=device),
                  wp.array([position], dtype=wp.vec3, device=device),
                  wp.array([frame], dtype=wp.mat33, device=device),
                  physics.model.geom_bodyid, original.body_link,
                  physics.data.xpos, physics.data.xmat, original.mesh_ids, original.axes,
                  env.index.object_body]
        for array in (depth, count_out, accepted_depth, accepted_count, original.any,
                      original.inner):
            array.zero_()
        accepted_min_depth.fill_(float("inf"))
        wp.launch(contact_links, dim=1, device=device,
                  inputs=[*inputs, 0.002, 0.5, original.any, original.inner])
        wp.launch(audit_contacts, dim=1, device=device,
                  inputs=[*inputs, table, 0.002, 0.5, depth, count_out,
                          accepted_depth, accepted_min_depth, accepted_count])
        np.testing.assert_array_equal(accepted_count.numpy() > 0, original.inner.numpy() > 0)
        assert accepted_count.numpy()[0, link] == int(accepted)
        assert accepted_depth.numpy()[0, link] == pytest.approx(-distance if accepted else 0)
        if accepted:
            assert accepted_min_depth.numpy()[0, link] == pytest.approx(-distance)
        assert count_out.numpy().sum() == int(category >= 0)
        if category >= 0:
            assert depth.numpy()[0, category] == pytest.approx(-distance)


@pytest.mark.parametrize("mode", ["hand_midpoint_v1", "dual_surface_witness_v1"])
def test_boundary_reward_audit_reads_actual_reward_without_changing_task_or_rng(
    object_bank, tmp_path, mode
):
    import torch
    import warp as wp

    from boya_blind_grasp.reward_audit import BoundaryRewardAudit
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"].update(episode_seconds=0.1, coverage_contact_mode=mode)
    bank = ObjectBank(tmp_path, object_bank.config)
    env = WarpTask(bank, worlds=2, evaluation=False)
    audit = BoundaryRewardAudit(env)
    action = torch.zeros((2, 17), device=env.device)
    action[:, :16] = torch.tensor(env.reference.open_pose, device=env.device)
    for _ in range(2):
        result = env.step(action)
        before = {name: getattr(env, name).clone()
                  for name in ("qpos", "qvel", "ctrl", "finger_command", "physics_steps")}
        inner = wp.to_torch(env.contacts.inner).clone()
        rng = env.generator.get_state().clone()
        global_rng = torch.random.get_rng_state().clone()
        audit.capture(result)
        for name, value in before.items():
            torch.testing.assert_close(getattr(env, name), value, rtol=0, atol=0)
        torch.testing.assert_close(wp.to_torch(env.contacts.inner), inner, rtol=0, atol=0)
        assert torch.equal(rng, env.generator.get_state())
        assert torch.equal(global_rng, torch.random.get_rng_state())
        np.testing.assert_array_equal(audit.rows[-1]["reward"], result[1].cpu().numpy())
    audit.export(tmp_path)
    with np.load(tmp_path / "reward_contact_boundaries.npz") as saved:
        np.testing.assert_allclose(saved["reward_dt"], [[0.084, 0.084], [0.016, 0.016]])
        assert saved["depth_m"].shape == (2, 2, 4)
        np.testing.assert_allclose(saved["reward_terms"].sum(-1), saved["reward"], atol=2e-7)
