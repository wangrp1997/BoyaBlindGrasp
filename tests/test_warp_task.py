import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1",
    reason="Set BOYA_TEST_CUDA=1 for physical CUDA integration checks",
)


@pytest.mark.parametrize("ik_reference", ["measured", "command", "bounded", "command_margin"])
def test_device_palm_control_matches_cpu_and_partial_reset_preserves_other_world(
    object_bank, ik_reference
):
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    reference = env.reference
    expected_velocity = reference.palm.velocity(
        reference.data, reference.reach_position, reference.reach_rotation
    )
    actual_velocity = env.palm_velocity(env.reach_position)[0].cpu().numpy()
    np.testing.assert_allclose(actual_velocity, expected_velocity, atol=2e-5)
    action = torch.zeros((2, 17), device="cuda")
    action[:, :16] = torch.tensor(reference.open_pose, device="cuda")
    for _ in range(3):
        observation, _, _, _, _ = env.step(action)
        cpu_observation, _, _, _, _ = reference.step(action[0].cpu().numpy())
    np.testing.assert_allclose(env.qpos[0].cpu().numpy(), reference.data.qpos, atol=8e-5)
    np.testing.assert_allclose(
        observation["student"][0].cpu().numpy(), cpu_observation["student"], atol=8e-5
    )
    assert env.physics.data.time.numpy()[0] == pytest.approx(0.252, abs=1e-6)
    before = {
        name: getattr(env, name)[0].clone()
        for name in (
            "qpos",
            "qvel",
            "ctrl",
            "elapsed",
            "finger_command",
            "history_q",
            "history_error",
            "wrist_violation",
        )
    }
    env.reset(torch.tensor([False, True], device="cuda"), variant=1, randomize=False)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name)[0], value, rtol=0, atol=0)
    assert env.variant_index.tolist() == [0, 1]
    assert env.elapsed[1] == 0


@pytest.mark.parametrize("ik_reference", ["command", "bounded", "command_margin"])
def test_command_reference_gpu_matches_cpu_for_deflected_actual_states(object_bank, ik_reference):
    import mujoco

    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
    env = WarpTask(object_bank, worlds=2, evaluation=True, capture_physics=False)
    env.qpos[:, env.palm_qpos[3]] += torch.tensor([0.25, -0.2], device=env.device)
    env.palm_command[1, 0] += 0.08
    env.physics.mw.forward(env.physics.model, env.physics.data)
    saved = {name: getattr(env, name).clone() for name in ("qpos", "qvel", "ctrl")}
    actual = env.palm_velocity(env.reach_position).cpu().numpy()
    expected = []
    for world in range(env.worlds):
        cpu = env.reference
        cpu.data.qpos[:] = env.qpos[world].cpu().numpy()
        mujoco.mj_forward(cpu.model, cpu.data)
        command = env.palm_command[world].cpu().numpy()
        following = cpu.palm.command(
            cpu.data, command, env.reach_position[world].cpu().numpy(),
            env.home_rotation[world].cpu().numpy(), env.task["physics_dt"],
        )
        expected.append((following - command) / env.task["physics_dt"])
    np.testing.assert_allclose(actual, expected, atol=3e-5)
    for name, value in saved.items():
        torch.testing.assert_close(getattr(env, name), value, rtol=0, atol=0)


def test_gpu_coverage_filters_match_cpu_for_object_table_and_self_contacts(object_bank):
    import mujoco
    import warp as wp

    from boya_blind_grasp.device_contacts import contact_links
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, evaluation=True, capture_physics=False)
    surface = next(
        s
        for s in env.reference.surfaces.surfaces.values()
        if env.reference.model.body(s.body).name == "palm"
    )
    triangles = surface.vertices[surface.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    face = int(np.argmax(normals @ surface.volar_axis))
    rotation = env.reference.data.xmat[surface.body].reshape(3, 3)
    position = env.reference.data.xpos[surface.body] + rotation @ triangles[face].mean(axis=0)
    normal = rotation @ normals[face]
    frame = np.eye(3, dtype=np.float32)
    frame[0] = normal
    device = env.physics.device
    count = wp.array([1], dtype=int, device=device)
    world = wp.array([0], dtype=int, device=device)
    distance = wp.array([0.0], dtype=float, device=device)
    geoms = wp.array([[surface.geom, env.bank.object_geoms[0]]], dtype=wp.vec2i, device=device)
    positions = wp.array([position], dtype=wp.vec3, device=device)
    frames = wp.array([frame], dtype=wp.mat33, device=device)
    contact = env.contacts
    link = list(env.index.contact_bodies).index(surface.body)
    reference = env.reference
    object_geom = env.bank.object_geoms[0]
    table_geom = reference.model.geom("table").id
    other_hand_geom = next(
        s.geom for s in reference.surfaces.surfaces.values() if s.body != surface.body
    )
    cases = (
        (surface.geom, object_geom, position, normal, 0.0, 1, 1),
        (surface.geom, object_geom, position, -normal, 0.0, 1, 0),
        (surface.geom, object_geom, position + normal * 0.02, normal, 0.0, 1, 0),
        (surface.geom, table_geom, position, normal, 0.0, 1, 0),
        (surface.geom, other_hand_geom, position, normal, 0.0, 0, 0),
        (surface.geom, object_geom, position, normal, 0.001, 0, 0),
        (object_geom, surface.geom, position, -normal, 0.0, 1, 1),
    )
    for first, second, contact_position, contact_normal, separation, any_flag, inner_flag in cases:
        frame[0] = contact_normal
        frames.assign(np.array([frame]))
        geoms.assign(np.array([[first, second]], dtype=np.int32))
        positions.assign(np.array([contact_position], dtype=np.float32))
        distance.assign(np.array([separation], dtype=np.float32))
        contact.any.zero_()
        contact.inner.zero_()
        wp.launch(
            contact_links,
            dim=1,
            device=device,
            inputs=[
                count,
                world,
                distance,
                geoms,
                positions,
                frames,
                env.physics.model.geom_bodyid,
                contact.body_link,
                env.physics.data.xpos,
                env.physics.data.xmat,
                contact.mesh_ids,
                contact.axes,
                env.index.object_body,
                0.002,
                0.5,
                contact.any,
                contact.inner,
            ],
        )
        gpu_any, gpu_inner = contact.any.numpy()[0], contact.inner.numpy()[0]
        assert gpu_any[link] == any_flag
        assert gpu_inner[link] == inner_flag
        assert int(gpu_inner.sum()) == inner_flag
        reference.data.ncon = 0
        cpu_contact = mujoco.MjContact()
        cpu_contact.geom = [first, second]
        cpu_contact.geom1, cpu_contact.geom2 = first, second
        cpu_contact.pos = contact_position
        cpu_contact.frame = frame.reshape(-1)
        cpu_contact.dist = separation
        assert mujoco.mj_addContact(reference.model, reference.data, cpu_contact) == 0
        cpu_any, cpu_inner = reference.surfaces.contacts(
            reference.model, reference.data, reference.index
        )
        np.testing.assert_array_equal(gpu_any, cpu_any)
        np.testing.assert_array_equal(gpu_inner, cpu_inner)


def test_gpu_open_hand_lift_and_high_score_do_not_reward_or_succeed_without_object(object_bank):
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, evaluation=True)
    env.reset(randomize=False, variant=0)
    initial_height = env.site_position[:, 2].clone()
    env.engaged.fill_(True)
    action = torch.ones((2, 17), device="cuda")
    action[:, :16] = torch.tensor(env.reference.open_pose, device="cuda")
    for _ in range(24):
        _, _, _, _, info = env.step(action)
    assert bool(env.phase.all())
    assert bool((env.site_position[:, 2] > initial_height + 0.1).all())
    assert bool((info["coverage"] == 0).all())
    assert bool((info["height"] < 0.001).all())
    assert bool((info["hold"] == 0).all())
    assert not bool(info["success"].any())


def test_gpu_hold_does_not_count_after_nominal_deadline(object_bank):
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"].update(evaluation_seconds=0.1, hold_seconds=0.101)
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    env.goal.copy_(env.object_position)
    action = torch.zeros((2, 17), device="cuda")
    action[:, :16] = torch.tensor(env.reference.open_pose, device="cuda")
    env.step(action)
    _, _, _, truncated, info = env.step(action)
    assert bool(truncated.all()) and not bool(info["success"].any())
    assert env.hold_steps.tolist() == [100, 100]


def test_cuda_loaded_wrist_stops_preserve_all_four_hardware_bounds(object_bank):
    import warp as wp

    from boya_blind_grasp.task import PaperTaskEnv
    from boya_blind_grasp.warp_backend import WarpPhysics

    reference = PaperTaskEnv(object_bank)
    physics = WarpPhysics(
        reference.model, reference.data, worlds=4,
        collision_kernel=object_bank.config["simulation"].get("warp_collision_kernel", "legacy"),
    )
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    qpos = wp.to_torch(physics.data.qpos)
    control = wp.to_torch(physics.data.ctrl)
    force = wp.to_torch(physics.data.qfrc_applied)
    rows = torch.arange(4, device="cuda")
    addresses, bounds, directions = [], [], []
    for world, (name, side) in enumerate((("FAJ3", 0), ("FAJ3", 1), ("FAJ1", 0), ("FAJ1", 1))):
        joint = reference.model.joint(name)
        address, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        bound = reference.model.jnt_range[joint.id, side]
        direction = -1.0 if side == 0 else 1.0
        qpos[world, address] = bound - direction * np.deg2rad(2)
        control[world, reference.model.actuator(name).id] = bound
        force[world, dof] = direction * 2.0
        addresses.append(address)
        bounds.append(bound)
        directions.append(direction)
    addresses = torch.tensor(addresses, device="cuda")
    bounds = torch.tensor(bounds, device="cuda")
    directions = torch.tensor(directions, device="cuda")
    maximum = torch.zeros(4, device="cuda")
    physics.mw.forward(physics.model, physics.data)
    for _ in range(500):
        physics.step()
        maximum = torch.maximum(maximum, directions * (qpos[rows, addresses] - bounds))
    assert bool(torch.isfinite(qpos).all())
    assert float(maximum.max()) < np.deg2rad(0.1)


def test_gpu_transient_wrist_overrun_is_rejected_even_when_final_angle_recovers(object_bank):
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=2, evaluation=True)
    action = torch.zeros((2, 17), device="cuda")
    action[:, :16] = torch.tensor(env.reference.open_pose, device="cuda")
    env.step(action)  # Exercise the existing CUDA graph on the faulted next step.
    env.qpos[0, env.palm_qpos[-1]] = env.palm_limits[-1, 0] - np.deg2rad(5)
    env.physics.mw.forward(env.physics.model, env.physics.data)
    with pytest.raises(FloatingPointError, match="wrist angle"):
        env.step(action)
    assert env.qpos[0, env.palm_qpos[-1]] >= env.palm_limits[-1, 0]


@pytest.mark.parametrize("ik_reference", ["measured", "command", "bounded", "command_margin"])
def test_gpu_reallocates_saturated_wrist_commands_like_cpu(object_bank, ik_reference):
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["palm_ik_reference"] = ik_reference
    env = WarpTask(object_bank, worlds=2, evaluation=True, capture_physics=False)
    reference = env.reference
    reference.palm_command[-2:] = reference.palm.limits[-2:, 0]
    env.palm_command[:, -2:] = env.palm_limits[-2:, 0]
    following = reference.palm.command(
        reference.data,
        reference.palm_command,
        reference.reach_position,
        reference.reach_rotation,
        reference.task["physics_dt"],
    )
    expected = (following - reference.palm_command) / reference.task["physics_dt"]
    actual = env.palm_velocity(env.reach_position).cpu().numpy()
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=3e-5)
    assert np.all(actual[:, -2:] >= 0)
    assert np.linalg.norm(actual[:, :6]) > 0.1
