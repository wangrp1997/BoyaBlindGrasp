"""Multiple support modes are sampled online without changing object draws."""

import copy
import json
import os

import numpy as np
import pytest
import torch

from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.support_poses import POSE_POOL_MODE
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


@pytest.fixture
def pool_setup(object_bank, tmp_path):
    poses = [[1., 0., 0., 0.], [0., 1., 0., 0.], [2**-.5, 0., 2**-.5, 0.]]
    entries = []
    for i, variant in enumerate(object_bank.variants):
        entries.append({
            "object_id": variant.object_id, "scale": variant.scale,
            "source_mesh_sha256": variant.source_sha256,
            "source_frame_center": variant.source_center.tolist(),
            "poses": [{"pose_wxyz": [0., 0., 0., *q]} for q in poses[:2 + i]],
        })
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"mode": POSE_POOL_MODE, "object_frame": "mesh_com_v1",
                                "production_compatible": True, "entries": entries}))
    config = copy.deepcopy(object_bank.config)
    config["task"].update(spawn_orientation=POSE_POOL_MODE, support_pose_catalog=str(path),
                          settle_mode="pose_window_v1", support_pose_max_attempts=4)
    return config, path


def test_cpu_pool_draws_and_explicit_pose_validation(pool_setup, tmp_path):
    config, _ = pool_setup
    bank = ObjectBank(tmp_path, config)
    assert bank.support_quaternions.shape == (2, 3, 4)
    np.testing.assert_array_equal(bank.support_pose_counts, [2, 3])
    env = PaperTaskEnv(bank)
    draws = []
    for i in range(16):
        env.reset(seed=i, variant=1, randomize=False)
        draws.append(env.support_pose_index)
        assert env.reset_ready and env.settling_steps >= 2000
    assert set(draws) == {0, 1, 2}
    with pytest.raises(ValueError, match="index"):
        env.reset(variant=0, support_pose=2)
    assert not env.reset_ready


def test_cpu_retry_retains_object_and_domain_draw(pool_setup, tmp_path, monkeypatch):
    config, _ = pool_setup
    env = PaperTaskEnv(ObjectBank(tmp_path, config))
    original = env._settle_initial_object
    calls = []

    def reject_first(item, address, table_top, settings):
        calls.append((env.variant_index, env.mass_multiplier, env.gain_multiplier,
                      env.speed_multiplier, env.data.qpos[address:address + 2].copy()))
        if len(calls) == 1:
            raise ResetNotSettledError("forced rejected proposal")
        return original(item, address, table_top, settings)

    monkeypatch.setattr(env, "_settle_initial_object", reject_first)
    env.reset(variant=1)
    assert len(calls) == 2 and env.support_pose_rejections == 1
    assert calls[0][:4] == calls[1][:4]
    np.testing.assert_array_equal(calls[0][4], calls[1][4])
    assert env.reset_ready


def test_cpu_retry_limit_and_explicit_probe_no_resampling(pool_setup, tmp_path, monkeypatch):
    config, _ = pool_setup
    env = PaperTaskEnv(ObjectBank(tmp_path, config))

    def fail(*args):
        raise ResetNotSettledError("rejected")

    monkeypatch.setattr(env, "_settle_initial_object", fail)
    with pytest.raises(ResetNotSettledError):
        env.reset(variant=0)
    assert env.support_pose_rejections == 4 and not env.reset_ready
    with pytest.raises(ResetNotSettledError):
        env.reset(variant=0, support_pose=1)
    assert env.support_pose_rejections == 1 and not env.reset_ready


def test_candidate_pool_rejected_for_learning(pool_setup, tmp_path):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO

    config, path = pool_setup
    data = json.loads(path.read_text())
    data["production_compatible"] = False
    path.write_text(json.dumps(data))
    env = CPUVectorTask(ObjectBank(tmp_path, config), worlds=1)
    with pytest.raises(ValueError, match="diagnostic only"):
        TeacherPPO(env, allow_no_prior=True)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="explicit CUDA opt-in")
def test_gpu_pool_prepared_reset_and_partial_isolation(pool_setup, tmp_path):
    import warp as wp

    from boya_blind_grasp.warp_task import WarpTask

    config, _ = pool_setup
    env = WarpTask(ObjectBank(tmp_path, config), worlds=8, capture_physics=False,
                   prepared_reset_worlds=8)
    env.reset()
    assert bool(env.reset_ready.all())
    assert bool((env.support_pose_index < env.support_pose_counts[env.variant_index]).all())
    assert int(env.prepared_reset_cursor) == 8
    before = {name: wp.to_torch(getattr(env.physics.data, name))[1:].clone()
              for name in ("qpos", "qvel", "time", "ctrl", "qacc_warmstart")}
    indices = env.support_pose_index[1:].clone()
    env.reset(mask=[True] + [False] * 7, variant=1, support_pose=2, randomize=False)
    assert int(env.support_pose_index[0]) == 2 and bool(env.reset_ready.all())
    torch.testing.assert_close(env.support_pose_index[1:], indices, atol=0, rtol=0)
    for name, value in before.items():
        torch.testing.assert_close(wp.to_torch(getattr(env.physics.data, name))[1:], value,
                                   atol=0, rtol=0)


def test_checkpoint_rejects_changed_pool_and_retry_policy(pool_setup, tmp_path):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    config, path = pool_setup
    env = CPUVectorTask(ObjectBank(tmp_path, config), worlds=1)
    checkpoint = tmp_path / "pool.pt"
    TeacherPPO(env, allow_no_prior=True).save(checkpoint)
    load_checkpoint(checkpoint, env)
    other = copy.deepcopy(config)
    other["task"]["support_pose_max_attempts"] = 3
    changed = CPUVectorTask(ObjectBank(tmp_path, other), worlds=1)
    with pytest.raises(ValueError, match="sampling/retry"):
        load_checkpoint(checkpoint, changed)
    data = json.loads(path.read_text())
    data["entries"][0]["poses"].pop()
    path.write_text(json.dumps(data))
    changed = CPUVectorTask(ObjectBank(tmp_path, config), worlds=1)
    with pytest.raises(ValueError, match="support pose catalog"):
        load_checkpoint(checkpoint, changed)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="explicit CUDA opt-in")
def test_gpu_retry_keeps_accepted_worlds_and_domain_draw(pool_setup, tmp_path, monkeypatch):
    import warp as wp

    from boya_blind_grasp.warp_task import WarpTask

    config, _ = pool_setup
    env = WarpTask(ObjectBank(tmp_path, config), worlds=4, capture_physics=False)
    original = env._settle_reset
    calls, accepted = [], {}

    def reject_one(mask, state, *args):
        calls.append((mask.clone(), env.variant_index.clone(), env.mass_multiplier.clone(),
                      env.gain_multiplier.clone(), env.speed_multiplier.clone()))
        original(mask, state, *args)
        if len(calls) == 1:
            accepted.update({name: value[1:].clone() for name, value in state.items()})
            env.reset_ready[0] = False
            raise ResetNotSettledError("forced", failures=[{"world": 0}])

    monkeypatch.setattr(env, "_settle_reset", reject_one)
    env.reset()
    assert len(calls) == 2 and calls[1][0].tolist() == [True, False, False, False]
    for first, second in zip(calls[0][1:], calls[1][1:]):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    for name, value in accepted.items():
        if name != "time":
            torch.testing.assert_close(wp.to_torch(getattr(env.physics.data, name))[1:], value,
                                       atol=0, rtol=0)
    assert env.support_pose_rejections.tolist() == [1, 0, 0, 0]
    assert bool(env.reset_ready.all())
