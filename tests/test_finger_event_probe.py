"""Verify load-event force attribution against native dynamics."""

import copy
import importlib.util
import os

import mujoco
import pytest

from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank

pytestmark = pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="CUDA check")


@pytest.mark.parametrize("sparse", [False, True])
def test_finger_event_probe_reads_loaded_constraints_without_mutating_state(
    object_bank, tmp_path, sparse
):
    import torch
    import warp as wp

    from boya_blind_grasp.warp_task import WarpTask

    spec = importlib.util.spec_from_file_location(
        "finger_event_probe_test", repository_root() / "scripts/probe_finger_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = copy.deepcopy(object_bank.config)
    config["finger_drive"] = {"mode": "limited_velocity_v2"}
    config["task"].update(physics_dt=0.0005, policy_steps=168, finger_speed=0.5)
    bank = ObjectBank(tmp_path, config)
    bank.model.opt.jacobian = (mujoco.mjtJacobian.mjJAC_SPARSE if sparse
                               else mujoco.mjtJacobian.mjJAC_DENSE)
    env = WarpTask(bank, worlds=2, evaluation=True)
    env.reset(variant=0, randomize=False)
    action = torch.cat((env.open_pose, env.tensor([0.0]))).expand(2, 17)
    env.step(action)
    # Known loaded limit and mimic constraints, solved by native forward().
    # Check the observer on a fixed native state, avoiding trajectory replay's
    # separate float32 contact-reduction variability.
    thumb = int(env.reference.model.joint("THJ3").qposadr[0])
    child = int(env.reference.model.joint("FFJ1").qposadr[0])
    parent = int(env.reference.model.joint("FFJ2").qposadr[0])
    env.qpos[1, thumb] = -0.02
    env.qpos[1, child], env.qpos[1, parent] = 0.2, 0.3
    env.physics.mw.forward(env.physics.model, env.physics.data)
    expected_qpos, expected_qvel = env.qpos.clone(), env.qvel.clone()
    probe = module.FingerEventProbe(env, [1])
    velocity = torch.zeros((env.worlds, 8), device=env.device)
    probe.begin(env, velocity)
    probe.end(env, 0)  # Compile before CUDA capture.
    graph = torch.cuda.CUDAGraph()
    previous_stream = wp.get_stream(env.physics.device)
    try:
        with torch.cuda.graph(graph):
            stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
            wp.set_stream(stream)
            with wp.ScopedCapture(stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL):
                probe.begin(env, velocity)
                probe.end(env, 0)
    finally:
        wp.set_stream(previous_stream)
    graph.replay()
    torch.testing.assert_close(env.qpos, expected_qpos, rtol=0, atol=0)
    torch.testing.assert_close(env.qvel, expected_qvel, rtol=0, atol=0)
    components = probe.fields["constraint_by_type"][:1]
    native = probe.fields["qfrc_constraint"][:1, :, env.index.finger_dofs]
    assert float(components[..., 3].abs().max()) > 1e-4  # real joint-limit load
    assert float(components[..., 0].abs().max()) > 1e-4  # real coupling load
    torch.testing.assert_close(components.sum(-1), native, rtol=2e-5, atol=2e-5)
    assert int(probe.sparse_width_excess) == 0
    inactive = torch.arange(env.physics.data.njmax, device=env.device)[None] >= wp.to_torch(
        env.physics.data.nefc)[:, None]
    wp.to_torch(env.physics.data.efc.force).masked_fill_(inactive, float("nan"))
    assert bool(torch.isfinite(probe.constraint_components(env)).all())
