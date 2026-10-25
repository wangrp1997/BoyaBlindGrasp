"""Verified spawn poses bind their geometry and preserve physical reset semantics."""

import copy
import json
import os

import mujoco
import numpy as np
import pytest
import torch

from boya_blind_grasp.support_poses import spawn_orientation
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.tensor_math import yaw_support_quat


@pytest.fixture
def support_setup(object_bank, tmp_path):
    quaternion = [2**-.5, 2**-.5, 0., 0.]
    catalog = {
        "mode": "verified_support_pose_v1", "object_frame": "mesh_com_v1",
        "entries": [{"object_id": variant.object_id, "scale": variant.scale,
                     "source_mesh_sha256": variant.source_sha256,
                     "source_frame_center": variant.source_center.tolist(),
                     "pose_wxyz": [0., 0., 0., *quaternion]}
                    for variant in object_bank.variants],
    }
    path = tmp_path / "poses.json"
    path.write_text(json.dumps(catalog))
    config = copy.deepcopy(object_bank.config)
    config["task"].update(spawn_orientation="verified_support_pose_v1",
                          support_pose_catalog=str(path), settle_mode="pose_window_v1")
    return config, path


def test_support_pose_fingerprints_and_legacy_identity(object_bank, support_setup, tmp_path):
    config, _ = support_setup
    bank = ObjectBank(tmp_path, config)
    assert bank.fingerprint != object_bank.fingerprint
    assert bank.metadata["spawn_orientation"] == "verified_support_pose_v1"
    legacy = copy.deepcopy(config)
    legacy["task"]["spawn_orientation"] = "mesh_frame"
    old = ObjectBank(tmp_path, legacy)
    assert old.fingerprint == object_bank.fingerprint
    assert old.metadata == object_bank.metadata


@pytest.mark.parametrize("failure", ["mesh", "frame", "quaternion", "missing"])
def test_support_catalog_rejects_wrong_asset_or_invalid_pose(support_setup, tmp_path, failure):
    config, path = support_setup
    data = json.loads(path.read_text())
    if failure == "mesh":
        data["entries"][0]["source_mesh_sha256"] = "bad"
    elif failure == "frame":
        data["entries"][0]["source_frame_center"][0] += .01
    elif failure == "quaternion":
        data["entries"][0]["pose_wxyz"][3:] = [0., 0., 0., 0.]
    else:
        data["entries"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="[Ss]upport pose"):
        ObjectBank(tmp_path, config)


def test_unknown_support_mode_rejected():
    with pytest.raises(ValueError, match="spawn orientation"):
        spawn_orientation({"spawn_orientation": "unsupported"})


def test_yaw_template_composition_matches_mujoco():
    yaw = np.array([-np.pi, -.7, 0., .3, np.pi])
    template = np.array([2**-.5, 2**-.5, 0., 0.])
    actual = yaw_support_quat(torch.tensor(yaw), torch.tensor(template).expand(5, 4)).numpy()
    for angle, quaternion in zip(yaw, actual, strict=True):
        expected = np.empty(4)
        mujoco.mju_mulQuat(expected, [np.cos(angle / 2), 0, 0, np.sin(angle / 2)], template)
        np.testing.assert_allclose(quaternion, expected, atol=1e-12)


def test_cpu_support_pose_is_only_initial_state_and_preserves_velocity(
    support_setup, tmp_path, monkeypatch
):
    config, _ = support_setup
    bank = ObjectBank(tmp_path, config)
    original = mujoco.mj_step
    first, final_velocity = [], []

    def capture(model, data):
        if not first:
            first.append(data.qpos[-4:].copy())
            np.testing.assert_array_equal(data.qvel[-6:], 0)
        original(model, data)
        final_velocity[:] = [data.qvel.copy()]

    monkeypatch.setattr(mujoco, "mj_step", capture)
    env = PaperTaskEnv(bank, evaluation=True)
    np.testing.assert_allclose(first[0], bank.support_quaternions[0], atol=1e-12)
    assert env.settling_steps >= 2000
    np.testing.assert_array_equal(env.data.qvel, final_velocity[0])


@pytest.mark.parametrize("saved_support_mode", [False, True])
def test_checkpoint_rejects_pose_mode_and_catalog_changes(
    support_setup, tmp_path, saved_support_mode
):
    from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO, load_checkpoint

    config, _ = support_setup
    support = CPUVectorTask(ObjectBank(tmp_path, config), worlds=1)
    old_config = copy.deepcopy(config)
    old_config["task"]["spawn_orientation"] = "mesh_frame"
    old = CPUVectorTask(ObjectBank(tmp_path, old_config), worlds=1)
    saved, other = (support, old) if saved_support_mode else (old, support)
    path = tmp_path / "checkpoint.pt"
    TeacherPPO(saved, allow_no_prior=True).save(path)
    load_checkpoint(path, saved)
    with pytest.raises(ValueError, match="spawn orientation"):
        load_checkpoint(path, other)
    if saved_support_mode:
        checkpoint = torch.load(path, weights_only=False)
        checkpoint["assets"]["support_pose_catalog_sha256"] = "different"
        torch.save(checkpoint, path)
        with pytest.raises(ValueError, match="support pose catalog"):
            load_checkpoint(path, support)


@pytest.mark.skipif(os.environ.get("BOYA_TEST_CUDA") != "1", reason="explicit CUDA opt-in")
def test_gpu_support_pose_partial_reset_preserves_other_world(support_setup, tmp_path):
    import warp as wp

    from boya_blind_grasp.warp_task import WarpTask

    config, _ = support_setup
    bank = ObjectBank(tmp_path, config)
    env = WarpTask(bank, worlds=2, capture_physics=False)
    env.reset(randomize=False, variant=env.tensor([0, 1], dtype=torch.long))
    before = {name: wp.to_torch(getattr(env.physics.data, name))[1].clone()
              for name in ("qpos", "qvel", "ctrl", "time", "qacc_warmstart")}
    env.reset(mask=[True, False], randomize=False, variant=1)
    for name, value in before.items():
        torch.testing.assert_close(wp.to_torch(getattr(env.physics.data, name))[1], value,
                                   atol=0, rtol=0)
    assert bool(env.reset_ready.all())
    expected = torch.as_tensor(bank.support_quaternions, device=env.device, dtype=torch.float32)
    dot = (env.qpos[:, -4:] * expected).sum(-1).abs()
    assert bool((dot > .99999).all())


def test_catalog_cannot_be_reused_with_different_collision_proxy(support_setup, object_bank):
    from boya_blind_grasp.support_poses import load_support_poses

    config, path = support_setup
    catalog = json.loads(path.read_text())
    catalog["collision_proxy_manifest_sha256"] = "selected-proxy-digest"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="collision proxy hash mismatch"):
        load_support_poses(config["task"], object_bank.variants)
    with pytest.raises(ValueError, match="collision proxy hash mismatch"):
        load_support_poses(config["task"], object_bank.variants, "different")
    quaternions, _ = load_support_poses(
        config["task"], object_bank.variants, "selected-proxy-digest"
    )
    assert quaternions.shape == (len(object_bank.variants), 4)
