import copy
import os
from types import SimpleNamespace

import numpy as np
import pytest

from boya_blind_grasp.training_dashboard import atomic_json, read_json

torch = pytest.importorskip("torch")


def test_recording_preserves_identity_across_reset_and_manual_request(tmp_path):
    pytest.importorskip("warp")
    from boya_blind_grasp.learning import Progress
    from boya_blind_grasp.training_capture import TrainingRecorder

    env = SimpleNamespace(
        device="cpu", worlds=2, task={"physics_dt": .001, "policy_steps": 84},
        policy_dt=.084, qpos=torch.zeros((2, 35)), qvel=torch.zeros((2, 34)),
        variant_index=torch.tensor([0, 1]), elapsed=torch.zeros(2),
        engaged=torch.zeros(2, dtype=torch.bool), phase=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool), rest_height=torch.ones(2),
        wrist_trace=None, physics_graph=None,
        object_estimate=torch.zeros((2, 3)), reach_position=torch.zeros((2, 3)),
        active_goal=torch.zeros((2, 3)),
        bank=SimpleNamespace(variants=[
            SimpleNamespace(object_id=str(i), scale=1.) for i in range(2)
        ]),
    )
    recorder = TrainingRecorder(env, tmp_path, seconds=.2, start_worker=False)
    before = env.qpos.clone()
    progress = Progress(iterations=12)
    atomic_json(tmp_path / "monitor/requests/request.json", {"reason": "manual"})
    for step in range(3):
        if step == 1:
            env.variant_index[:] = torch.tensor([1, 0])
            env.elapsed.zero_()  # A real reset cut, never interpolated in the renderer.
        action = torch.zeros((2, 17))
        action[:, -1] = .25 + step * .1
        recorder.before_step(progress, action=action)
        env.active_goal.fill_(step + 1)  # This step's target is selected after before_step.
        torch.testing.assert_close(env.qpos, before)
        for index in range(84):
            recorder.observer.end(env, index)
        env.elapsed += .084
        recorder.after_step(progress)
    paths = list((tmp_path / "monitor/clips").glob("*/clip.json"))
    assert len(paths) == 1
    clip = read_json(paths[0])
    assert clip["status"] == "captured" and clip["reason"] == "manual"
    assert clip["dynamics_resimulated"] is False
    assert not list((tmp_path / "monitor/requests").glob("*.json"))
    with np.load(paths[0].parent / "motion.npz") as motion:
        assert np.all(np.diff(motion["time"]) > 0)
        assert motion["time"][-1] == pytest.approx(.252)
        assert (np.diff(motion["elapsed"], axis=0) < 0).any()
        np.testing.assert_array_equal(motion["variant_index"][-1], [1, 0])
        np.testing.assert_array_equal(motion["qpos"][-1], before.numpy())
        np.testing.assert_array_equal(motion["active_goal"][0], np.zeros((2, 3)))
        np.testing.assert_array_equal(motion["active_goal"][-1], np.full((2, 3), 3.))
        np.testing.assert_allclose(motion["action_score"][-1], [.45, .45])
    recorder.close(progress)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="Requires CUDA")
@pytest.mark.parametrize("resolved", [False, True, "recovery"])
def test_graph_video_observer_does_not_change_warp_step(object_bank, tmp_path, resolved):
    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.learning import Progress
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.training_capture import ContactMonitor, TrainingRecorder
    from boya_blind_grasp.warp_task import WarpTask

    if resolved:
        config = copy.deepcopy(object_bank.config)
        config["task"].update(physics_dt=.0005, policy_steps=168,
                              palm_ik_reference="command_margin")
        if resolved == "recovery":
            config["task"]["arm_reach_mode"] = "guarded_reacquire_v1"
        config["simulation"].update(
            integrator="discrete", mimic_constraint_mode="rigid_ratio_v1",
            normal_contact_profile="discrete_resolved_v1", mesh_polygon_normal_mode="newell_v1",
        )
        # Collision kernels are process-wide; inherit the fixture's selected mode.
        object_bank = ObjectBank(tmp_path, config)
    env = WarpTask(object_bank, worlds=2, evaluation=True)
    snapshot = TaskSnapshot.capture(env)
    action = torch.zeros((2, 17), device=env.device)
    action[:, :16] = torch.tensor(env.reference.open_pose, device=env.device)
    baseline = env.step(action)
    expected = {name: getattr(env, name).clone() for name in ("qpos", "qvel", "ctrl", "elapsed")}
    snapshot.restore(env)
    env.physics_graph = None
    recorder = TrainingRecorder(env, tmp_path, seconds=.084, start_worker=False)
    recorder.before_step(Progress(), action=action)
    result = env.step(action)
    recorder.after_step(Progress())
    for name, value in expected.items():
        # Independent GPU contact reductions need not be bitwise deterministic.
        # Use the production snapshot replay tolerances, without changing that test.
        tolerance = 2e-5 if name == "qvel" else 2e-6 if name == "qpos" else 0
        torch.testing.assert_close(getattr(env, name), value, atol=tolerance, rtol=0)
    torch.testing.assert_close(result[1], baseline[1], atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(recorder.observer.qpos[-1], env.qpos[recorder.observer.worlds])
    from boya_blind_grasp.reward_audit import BoundaryRewardAudit

    measured = ContactMonitor(env).sample()
    audit = BoundaryRewardAudit(env)
    audit.capture(result)
    np.testing.assert_allclose(list(measured.values()), audit.depth.numpy().max(axis=0) * 1000,
                               atol=1e-6, rtol=1e-6)
    for name, value in expected.items():
        tolerance = 2e-5 if name == "qvel" else 2e-6 if name == "qpos" else 0
        torch.testing.assert_close(getattr(env, name), value, atol=tolerance, rtol=0)
    clip = next((tmp_path / "monitor/clips").glob("*/motion.npz"))
    with np.load(clip) as motion:
        np.testing.assert_array_equal(motion["qpos"][-1], env.qpos.cpu().numpy())
        np.testing.assert_array_equal(motion["active_goal"][-1], env.active_goal.cpu().numpy())
        np.testing.assert_array_equal(motion["reach_position"][-1],
                                      env.reach_position.cpu().numpy())
        np.testing.assert_array_equal(motion["object_estimate"][-1],
                                      env.object_estimate.cpu().numpy())
        np.testing.assert_array_equal(motion["action_score"][-1], action[:, -1].cpu().numpy())
        if resolved == "recovery":
            np.testing.assert_array_equal(motion["recovery_stage"][-1],
                                          env.recovery_stage.cpu().numpy())
    recorder.close(Progress())
