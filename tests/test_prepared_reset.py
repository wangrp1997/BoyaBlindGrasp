"""Fresh buffered reset samples, partial isolation, replay and PPO boundaries."""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("BOYA_TEST_CUDA") != "1", reason="Physical CUDA prepared reset comparison")


@pytest.mark.parametrize("reach_mode", ["initial_estimate", "guarded_reacquire_v1"])
def test_prepared_samples_are_consumed_once_and_snapshot_restores_queue(
    object_bank, monkeypatch, tmp_path, reach_mode
):
    import torch
    import warp as wp

    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.prepared_reset import INTEGRATION_FIELDS, RESET_FIELDS
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.warp_task import WarpTask

    if reach_mode != "initial_estimate":
        object_bank.config["task"]["arm_reach_mode"] = reach_mode
        object_bank = ObjectBank(tmp_path, object_bank.config)
    env = WarpTask(object_bank, worlds=4, capture_physics=False, capture_reset=True,
                   prepared_reset_worlds=4)
    mask = torch.tensor([False, False, True, False], device=env.device)
    env.reset(mask)
    assert env.last_reset_profile["refills"] == 1
    assert env.last_reset_profile["buffer_remaining"] == 3
    source = env._prepared_reset.source
    saved = TaskSnapshot.capture(env)
    assert any(key.startswith("prepared_reset.") for key in saved.values)
    fields = [name for name in RESET_FIELDS if getattr(env, name, None) is not None]
    before = {name: getattr(env, name)[~mask].clone() for name in fields}
    integration_before = {name: wp.to_torch(getattr(env.physics.data, name))[~mask].clone()
                          for name in INTEGRATION_FIELDS}
    model_before = {name: value[~mask].clone() for name, value in env.model_fields.items()}
    generator = env.generator.get_state().clone()
    original = source.physics.step

    def no_more_settling():
        raise AssertionError("An already prepared sample must not run new physics")

    monkeypatch.setattr(source.physics, "step", no_more_settling)
    env.reset(mask)
    assert env.last_reset_profile["refills"] == 0
    assert int(env.prepared_reset_cursor) == 2
    for name in fields:
        torch.testing.assert_close(getattr(env, name)[mask], getattr(source, name)[1:2],
                                   atol=0, rtol=0)
        torch.testing.assert_close(getattr(env, name)[~mask], before[name], atol=0, rtol=0)
    for name, value in integration_before.items():
        torch.testing.assert_close(wp.to_torch(getattr(env.physics.data, name))[~mask], value,
                                   atol=0, rtol=0)
    for name, value in model_before.items():
        torch.testing.assert_close(env.model_fields[name][~mask], value, atol=0, rtol=0)
        torch.testing.assert_close(env.model_fields[name][mask], source.model_fields[name][1:2],
                                   atol=0, rtol=0)
    torch.testing.assert_close(env.generator.get_state(), generator, atol=0, rtol=0)
    expected = env.qpos.clone()
    env.reset(mask)
    assert int(env.prepared_reset_cursor) == 3
    saved.restore(env)
    assert int(env.prepared_reset_cursor) == 1
    env.reset(mask)
    torch.testing.assert_close(env.qpos, expected, atol=0, rtol=0)
    env.reset(mask)  # cursor=3, leaving one old sample.
    monkeypatch.setattr(source.physics, "step", original)
    tail = source.qpos[3].clone()
    wrap_saved = TaskSnapshot.capture(env)
    mask = torch.tensor([True, True, False, False], device=env.device)
    env.reset(mask)
    assert env.last_reset_profile["refills"] == 1
    assert int(env.prepared_reset_cursor) == 1
    assert env.last_reset_profile["samples_reused"] == 0
    torch.testing.assert_close(env.qpos[0], tail, atol=0, rtol=0)
    torch.testing.assert_close(env.qpos[1], source.qpos[0], atol=0, rtol=0)
    expected = env.qpos.clone()
    generator = env.generator.get_state().clone()
    wrap_saved.restore(env)
    env.reset(mask)
    torch.testing.assert_close(env.qpos, expected, atol=2e-5, rtol=0)
    torch.testing.assert_close(env.generator.get_state(), generator, atol=0, rtol=0)
    # Explicit diagnostic resets bypass randomized buffering without consuming it.
    env.reset(mask, variant=0, randomize=False)
    assert int(env.prepared_reset_cursor) == 1
    assert env.last_reset_profile["implementation"] == "cuda_graph_v1"


def test_unaccepted_prepared_batch_raises_without_resampling(object_bank, monkeypatch):
    import torch

    from boya_blind_grasp.settling import ResetNotSettledError
    from boya_blind_grasp.warp_task import WarpTask

    env = WarpTask(object_bank, worlds=4, capture_physics=False, capture_reset=True,
                   prepared_reset_worlds=4)
    mask = torch.tensor([False, True, False, False], device=env.device)
    before = env.qpos[~mask].clone()
    calls = []

    def reject():
        calls.append(1)
        raise ResetNotSettledError("synthetic strict reset failure")

    monkeypatch.setattr(env._prepared_reset.source, "reset", reject)
    with pytest.raises(ResetNotSettledError):
        env.reset(mask)
    assert len(calls) == 1
    assert not env.reset_ready[mask].any()
    torch.testing.assert_close(env.qpos[~mask], before, atol=0, rtol=0)


@pytest.mark.parametrize("reach_mode", ["initial_estimate", "guarded_reacquire_v1"])
def test_prepared_resets_preserve_recurrent_ppo_episode_boundaries(
    object_bank, tmp_path, reach_mode
):
    import torch

    from boya_blind_grasp.learning import TeacherPPO
    from boya_blind_grasp.task import ObjectBank
    from boya_blind_grasp.warp_task import WarpTask

    object_bank.config["task"]["episode_seconds"] = .168  # Unit-test horizon only.
    if reach_mode != "initial_estimate":
        object_bank.config["task"]["arm_reach_mode"] = reach_mode
        object_bank = ObjectBank(tmp_path, object_bank.config)
    object_bank.config["ppo"].update(rollout_steps=4, sequence_length=2, epochs=1,
                                     minibatch_worlds=2)
    env = WarpTask(object_bank, worlds=4, capture_physics=False, capture_reset=True,
                   prepared_reset_worlds=4)
    trainer = TeacherPPO(env, allow_no_prior=True)
    rollout = trainer.collect()
    assert trainer.progress.episodes == 8
    assert rollout["done"][1::2].all()
    assert not rollout["done"][::2].any()
    assert rollout["starts"][::2].all()
    assert not rollout["starts"][1::2].any()
    assert torch.count_nonzero(trainer.actor_hidden) == 0
    assert torch.count_nonzero(trainer.critic_hidden) == 0
    statistics = trainer.update(rollout)
    assert statistics["gradient_norm"] > 0
