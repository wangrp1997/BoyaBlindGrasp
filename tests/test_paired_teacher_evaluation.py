"""Check that pairing changes the policy but cannot relax physics or reset scenes."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import evaluate_paired_teacher as paired


def checkpoint():
    return dict(
        kind="teacher",
        progress={"iterations": 2000},
        configuration=dict(
            task=dict(
                spawn_orientation="verified_support_pose_v1",
                support_pose_catalog="single.json",
                gamma_high=0.75,
            ),
            simulation={"dt": 0.0005},
            ppo={"learning_rate": 0.0003},
        ),
        assets=dict(
            spawn_orientation="verified_support_pose_v1",
            support_pose_catalog_sha256="single",
            fingerprint="single",
            finger_drive={"mode": "limited_velocity_v2"},
        ),
        interface={"actions": 17},
        prior=dict(mode="retargeted_pca", beta=0.5, mean=np.zeros(16), basis=np.eye(16)[:6]),
        model={"actor.weight": torch.ones(3, 4)},
    )


def test_completed_multistable_policy_can_run_fixed_single_pose_evaluation():
    reference = checkpoint()
    target = copy.deepcopy(reference)
    target["configuration"]["task"].update(
        spawn_orientation="verified_support_pose_pool_v1",
        support_pose_catalog="multi.json",
        support_pose_sampling="uniform_modes_v1",
        support_pose_max_attempts=4,
    )
    target["assets"].update(
        spawn_orientation="verified_support_pose_pool_v1",
        support_pose_catalog_sha256="multi",
        fingerprint="multi",
        support_pose_counts=[2],
        support_pose_production_compatible=True,
    )
    target["model"]["actor.weight"] *= 2
    original = copy.deepcopy(target)
    assert paired.checkpoint_contract(target, reference)["production_loader_unchanged"]
    assert target["assets"] == original["assets"]
    assert torch.equal(target["model"]["actor.weight"], original["model"]["actor.weight"])


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("task", "gamma_high", 0.5),
        ("task", "coverage_weight", 3),
        ("simulation", "dt", 0.004),
        ("ppo", "learning_rate", 0.003),
    ],
)
def test_non_spawn_configuration_changes_are_rejected(section, key, value):
    reference = checkpoint()
    target = copy.deepcopy(reference)
    target["configuration"][section][key] = value
    with pytest.raises(ValueError, match="Non-spawn"):
        paired.checkpoint_contract(target, reference)


@pytest.mark.parametrize("part", ["assets", "interface", "prior", "weights", "progress"])
def test_physics_interface_prior_invalid_network_or_unfinished_training_rejected(part):
    reference = checkpoint()
    target = copy.deepcopy(reference)
    if part == "assets":
        target["assets"]["finger_drive"]["mode"] = "motor"
    elif part == "interface":
        target["interface"]["actions"] = 21
    elif part == "prior":
        target["prior"]["mean"][0] = 0.1
    elif part == "weights":
        target["model"]["actor.weight"][0, 0] = float("nan")
    else:
        target["progress"]["iterations"] = 1999
    with pytest.raises(ValueError):
        paired.checkpoint_contract(target, reference)


def result():
    return dict(
        status="valid",
        initial=dict(
            object_pose=[1, 2, 3, 1, 0, 0, 0],
            goal=[1, 2, 4],
            mass_multiplier=1.0,
            gain_multiplier=1.0,
            speed_multiplier=1.0,
            settling_steps=4000,
        ),
    )


@pytest.mark.parametrize("change", ["pose", "goal", "settling_steps", "mass_multiplier"])
def test_same_seed_is_not_substituted_for_measuring_equal_initial_scene(change):
    reference = result()
    candidate = copy.deepcopy(reference)
    assert paired.initial_difference(candidate, reference) == 0
    if change == "pose":
        candidate["initial"]["object_pose"][0] += 0.001
    elif change == "goal":
        candidate["initial"]["goal"][2] += 0.1
    else:
        candidate["initial"][change] += 1
    with pytest.raises(ValueError, match="Paired"):
        paired.initial_difference(candidate, reference)


def test_reference_validates_actual_environment_and_target_is_returned(monkeypatch, tmp_path):
    target = checkpoint()
    reference = copy.deepcopy(target)
    monkeypatch.setattr(paired.core, "WORKER", {"root": tmp_path})
    monkeypatch.setattr(paired, "load_pair", lambda root: (target, reference, {"checked": True}))
    actual_env = object()
    calls = []

    def loader(path, env, *, require_same_assets):
        calls.append((path, env, require_same_assets))
        raise ValueError("physical mismatch")

    monkeypatch.setattr(paired, "production_load_checkpoint", loader)
    with pytest.raises(ValueError, match="physical mismatch"):
        paired.validate_environment(tmp_path / "teacher.pt", actual_env, require_same_assets=False)
    assert calls == [(tmp_path / "reference_teacher.pt", actual_env, False)]
    monkeypatch.setattr(paired, "production_load_checkpoint", lambda *a, **kw: reference)
    assert paired.validate_environment(tmp_path / "teacher.pt", actual_env) is target
    with pytest.raises(ValueError, match="Unexpected"):
        paired.validate_environment(Path("other.pt"), actual_env)
