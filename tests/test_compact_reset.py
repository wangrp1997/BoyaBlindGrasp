"""Physical state isolation and continuous acceptance for sparse reset batches."""

import copy
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="Physical CUDA compact reset comparison")


def test_sparse_reset_uses_small_batch_and_preserves_other_episodes(object_bank, tmp_path):
    import torch
    import warp as wp

    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.warp_task import WarpTask

    config = copy.deepcopy(object_bank.config)
    config["task"].update(settle_mode="pose_window_v1", physics_dt=.0005, policy_steps=168)
    config["simulation"].update(integrator="discrete", mimic_constraint_mode="rigid_ratio_v1",
                                normal_contact_profile="discrete_resolved_v1",
                                mesh_polygon_normal_mode="newell_v1")
    env = WarpTask(ObjectBank(tmp_path, config), worlds=8, capture_physics=False,
                   capture_reset=True)
    variants = torch.arange(8, device=env.device) % 2
    env.reset(variant=variants, randomize=False)
    action = torch.zeros((8, 17), device=env.device)
    action[:, :16] = env.open_pose
    env.step(action)
    state_fields = ("qpos", "qvel", "ctrl", "history_q", "history_error", "elapsed", "phase",
                    "engaged", "settling_steps", "reset_ready", "finger_command", "palm_command")
    for selected in ([5], [1, 6]):
        mask = torch.zeros(8, dtype=torch.bool, device=env.device)
        mask[selected] = True
        saved = TaskSnapshot.capture(env)
        before = {name: getattr(env, name)[~mask].clone() for name in state_fields}
        model_before = {name: value[~mask].clone() for name, value in env.model_fields.items()}
        env.compact_reset = False
        env.reset(mask, variant=variants.flip(0), randomize=False)
        expected = {name: getattr(env, name).clone() for name in state_fields}
        generator = env.generator.get_state().clone()
        saved.restore(env)
        env.compact_reset = True
        env.reset(mask, variant=variants.flip(0), randomize=False)
        assert env.last_reset_profile["implementation"] == "compact_cuda_graph_v1"
        assert env.last_reset_profile["physics_worlds"] == (1 if len(selected) == 1 else 4)
        assert env.last_reset_profile["acceptance_check_interval"] == 1
        assert env.reset_ready.all()
        torch.testing.assert_close(env.generator.get_state(), generator, atol=0, rtol=0)
        for name, value in expected.items():
            torch.testing.assert_close(getattr(env, name), value, atol=2e-5, rtol=0)
        for name, value in before.items():
            torch.testing.assert_close(getattr(env, name)[~mask], value, atol=0, rtol=0)
        for name, value in model_before.items():
            torch.testing.assert_close(env.model_fields[name][~mask], value, atol=0, rtol=0)
        # The copied randomized model rows belong to the requested parent worlds.
        compact = env._compact_resets[env.last_reset_profile["physics_worlds"]]
        for name, value in compact.model_fields.items():
            torch.testing.assert_close(value[:len(selected)], env.model_fields[name][mask],
                                       atol=0, rtol=0)
        assert wp.to_torch(compact.batch.physics.data.qpos).shape[0] < env.worlds


def test_sparse_reset_rejects_substep_motion_and_reports_parent_world(object_bank, monkeypatch):
    import torch
    import warp as wp

    from boya_blind_grasp.settling import ResetNotSettledError
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"].update(settle_mode="pose_window_v1", settle_max_seconds=2.1)
    env = WarpTask(object_bank, worlds=8, capture_physics=False, capture_reset=True)
    dt = env.task["physics_dt"]
    address = env.index.object_qpos

    def samples(model, data):
        time = wp.to_torch(data.time)
        qpos = wp.to_torch(data.qpos)
        time.add_(dt)
        qpos[:, address] = .25 + ((time >= .503) & (time < .505)).float() * .002
        wp.to_torch(data.qvel).zero_()

    monkeypatch.setattr(env.physics.mw, "step", samples)
    mask = torch.zeros(8, dtype=torch.bool, device=env.device)
    mask[6] = True
    before = env.qpos[~mask].clone()
    with pytest.raises(ResetNotSettledError) as caught:
        env.reset(mask, variant=0, randomize=False)
    assert [failure["world"] for failure in caught.value.failures] == [6]
    assert env.last_reset_profile["substeps_submitted"] == round(2.1 / dt)
    assert not env.reset_ready[6]
    torch.testing.assert_close(env.qpos[~mask], before, atol=0, rtol=0)
