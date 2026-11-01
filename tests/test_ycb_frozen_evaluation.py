"""Check evaluation quotas, scientific denominators and resume provenance."""

import copy
import json
from collections import Counter

import pytest

from scripts.evaluate_ycb_frozen import (
    aggregate,
    digest,
    existing_result,
    json_digest,
    reset_pose_only,
    trials_for,
    validate_protocol,
    wilson,
)


def test_balanced_schedule_has_no_replacement_or_seed_collisions():
    objects = [f"object_{i:03}" for i in range(79)]
    trials = trials_for(objects, [0.8, 1.0, 1.2], 5, 20261101)
    assert len(trials) == len({t["trial_id"] for t in trials}) == 1185
    assert len({t["seed"] for t in trials}) == 1185
    assert set(Counter((t["object_id"], t["scale"]) for t in trials).values()) == {5}
    assert Counter(t["repeat"] for t in trials) == dict.fromkeys(range(5), 237)
    assert trials == trials_for(objects[::-1], [0.8, 1.0, 1.2], 5, 20261101)
    assert trials != trials_for(objects, [0.8, 1.0, 1.2], 5, 20261102)


def records_for(trials, outcomes):
    return [
        dict(
            **t, status="valid" if success is not None else "initialization_error", success=success
        )
        for t, success in zip(trials, outcomes, strict=True)
    ]


def test_ever_grasped_does_not_inflate_single_window_object_fraction():
    protocol = dict(objects=["a", "b"], scales=[1.0], repeats=2)
    trials = trials_for(protocol["objects"], protocol["scales"], 2, 0)
    records = records_for(trials, [True, False, False, True])
    report = aggregate(protocol, trials, records)
    assert report["ever_grasped_objects"] == 2
    assert report["window_success_rate"] == 0.5
    assert report["equal_variant_macro_success_rate"] == 0.5
    assert [s["object_fraction"] for s in report["single_window_sweeps"]] == [0.5, 0.5]
    assert [v["success_rate"] for v in report["per_variant"]] == [0.5, 0.5]


def test_reset_error_remains_visible_without_silent_replacement_or_false_failure():
    protocol = dict(objects=["a", "b"], scales=[1.0], repeats=2)
    trials = trials_for(protocol["objects"], protocol["scales"], 2, 0)
    records = records_for(trials[:2], [True, None])
    report = aggregate(protocol, trials, records)
    assert (report["planned"], report["completed"], report["valid"], report["errors"]) == (
        4,
        2,
        1,
        1,
    )
    assert report["window_success_rate"] == 1.0
    assert report["equal_variant_macro_success_rate"] is None
    assert all(s["object_fraction"] is None for s in report["single_window_sweeps"])
    assert report["per_variant"][1]["planned"] == 2
    assert report["per_variant"][1]["errors"] == 1


def test_confidence_intervals_express_small_sample_uncertainty():
    assert wilson(0, 0) is None
    assert wilson(0, 10) == pytest.approx([0.0, 0.2775327998628892])
    assert wilson(10, 10) == pytest.approx([0.7224672001371107, 1.0])
    assert wilson(5, 10) == pytest.approx([0.236593090512564, 0.763406909487436])


@pytest.mark.parametrize(
    "field", ["seed", "object_id", "scale", "protocol_sha256", "checkpoint_sha256"]
)
def test_resume_rejects_cross_protocol_or_changed_trial(tmp_path, field):
    trial = trials_for(["a"], [1.0], 1, 0)[0]
    protocol = dict(identity_sha256="protocol", checkpoint_sha256="weights")
    result = dict(**trial, protocol_sha256="protocol", checkpoint_sha256="weights", status="valid")
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    assert existing_result(path, trial, protocol) == result
    result[field] = "tampered"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="another protocol or trial"):
        existing_result(path, trial, protocol)


def test_identity_hash_is_independent_of_dict_order_but_sensitive_to_sampling():
    assert json_digest({"a": 1, "b": 2}) == json_digest({"b": 2, "a": 1})
    assert json_digest({"seed": 0}) != json_digest({"seed": 1})


@pytest.mark.parametrize(
    "tamper", ["configuration.toml", "trials", "dataset", "runtime", "protocol"]
)
def test_preflight_rejects_changed_frozen_inputs(tmp_path, tamper):
    (tmp_path / "run_source").mkdir()
    (tmp_path / "ycb").mkdir()
    files = {
        "teacher.pt": "checkpoint_sha256",
        "configuration.toml": "config_sha256",
        "position_prior.npz": "prior_sha256",
        "run_source/evaluate_ycb_frozen.py": "source_sha256",
        "ycb/manifest.json": "dataset_manifest_sha256",
    }
    protocol = {"data_root": str(tmp_path), "runtime_root": str(tmp_path)}
    for name, key in files.items():
        path = tmp_path / name
        path.write_text("original")
        protocol[key] = digest(path)
    runtime = tmp_path / "runtime.py"
    runtime.write_text("original")
    protocol["runtime_files_sha256"] = {"runtime.py": digest(runtime)}
    trials = trials_for(["a"], [1.0], 1, 0)
    protocol["trials_sha256"] = json_digest(trials)
    protocol["identity_sha256"] = json_digest(protocol)
    validate_protocol(tmp_path, protocol, trials)
    if tamper == "trials":
        trials[0]["seed"] += 1
    elif tamper == "protocol":
        protocol["data_root"] = "changed"
    else:
        name = {"dataset": "ycb/manifest.json", "runtime": "runtime.py"}.get(tamper, tamper)
        (tmp_path / name).write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        validate_protocol(tmp_path, protocol, trials)


def test_pose_reset_restores_evaluation_flag_even_after_rejected_initialization():
    class RejectingEnvironment:
        evaluation = True
        config = {"randomization": {"mass_multiplier": [0.5, 1.5]}}

        def reset(self, **kwargs):
            assert self.evaluation is False
            assert self.randomization["mass_multiplier"] == [1.0, 1.0]
            raise RuntimeError("Rejected initial pose")

    env = RejectingEnvironment()
    original = copy.deepcopy(env.config)
    with pytest.raises(RuntimeError, match="Rejected initial pose"):
        reset_pose_only(env, 1, 0)
    assert env.evaluation is True
    assert env.config == original
