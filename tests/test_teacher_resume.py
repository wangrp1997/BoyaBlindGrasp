"""Continuation must preserve Adam momentum, provenance and cumulative outcomes."""

import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from boya_blind_grasp.learning import CPUVectorTask, TeacherPPO  # noqa: E402
from boya_blind_grasp.training_resume import load_training_history  # noqa: E402


def trained_teacher(object_bank):
    torch.set_num_threads(2)
    object_bank.config["task"]["episode_seconds"] = 0.168
    object_bank.config["ppo"].update(
        rollout_steps=4, sequence_length=2, epochs=1, minibatch_worlds=1,
    )
    env = CPUVectorTask(object_bank, worlds=1, seed=4)
    trainer = TeacherPPO(env, allow_no_prior=True, seed=4)
    trainer.update(trainer.collect())
    return trainer


def test_resume_preserves_adam_and_next_update_with_fresh_episodes(object_bank, tmp_path):
    original = trained_teacher(object_bank)
    path = tmp_path / "teacher.pt"
    original.save(path)
    env = CPUVectorTask(object_bank, worlds=1, seed=4)
    resumed = TeacherPPO(env, allow_no_prior=True, seed=4)
    metadata = resumed.resume(path)
    assert resumed.progress == original.progress
    assert resumed.initialization == original.initialization
    assert metadata["starting_progress"] == asdict(original.progress)
    assert metadata["exact_trajectory_continuation"] is False
    assert metadata["episode_state"] == "fresh_strict_reset"
    assert bool(resumed.starts.all())
    assert not torch.count_nonzero(resumed.actor_hidden)
    assert not torch.count_nonzero(resumed.critic_hidden)
    torch.testing.assert_close(resumed.teacher.state_dict(), original.teacher.state_dict())
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict())

    # The same next minibatch must produce the same parameters/Adam moments.
    # A weights-only restart would diverge here even with matching random draws.
    rollout = resumed.collect()
    rng = torch.get_rng_state()
    original.update(rollout)
    torch.set_rng_state(rng)
    resumed.update(rollout)
    torch.testing.assert_close(resumed.teacher.state_dict(), original.teacher.state_dict())
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict())
    assert resumed.progress.iterations == 2
    assert resumed.progress.transitions == 8
    saved = tmp_path / "resumed.pt"
    resumed.save(saved)
    checkpoint = torch.load(saved, weights_only=False)
    assert checkpoint["training_continuation"] == metadata
    with pytest.raises(ValueError, match="fresh trainer"):
        resumed.resume(path)


@pytest.mark.parametrize("change, message", [
    ("reward", "identical training configuration"),
    ("ppo", "identical training configuration"),
    ("worlds", "world count and backend"),
    ("backend", "world count and backend"),
    ("student", "teacher checkpoint"),
    ("pilot", "Pilot checkpoints"),
    ("missing_adam", "no Adam state"),
    ("progress", "progress is inconsistent"),
])
def test_resume_rejects_changed_training_or_incomplete_state(
    object_bank, tmp_path, change, message,
):
    original = trained_teacher(object_bank)
    path = tmp_path / "teacher.pt"
    original.save(path)
    checkpoint = torch.load(path, weights_only=False)
    if change == "reward":
        checkpoint["configuration"]["task"]["height_weight"] += 1
    elif change == "ppo":
        checkpoint["configuration"]["ppo"]["learning_rate"] *= 2
    elif change == "worlds":
        checkpoint["actual_worlds"] += 1
    elif change == "backend":
        checkpoint["backend"] = "OtherTask"
    elif change == "student":
        checkpoint["kind"] = "student"
    elif change == "pilot":
        checkpoint["finger_drive_pilot"] = {"formal_training_accepted": False}
    elif change == "missing_adam":
        checkpoint["optimizer"]["state"] = {}
    elif change == "progress":
        checkpoint["progress"]["transitions"] += 1
    torch.save(checkpoint, path)
    env = CPUVectorTask(object_bank, worlds=1, seed=4)
    resumed = TeacherPPO(env, allow_no_prior=True, seed=4)
    with pytest.raises(ValueError, match=message):
        resumed.resume(path)
    assert resumed.progress.iterations == 0
    assert not resumed.optimizer.state


def history_fixture(tmp_path):
    progress = dict(iterations=2, transitions=8, episodes=3, successful_episodes=1,
                    failed_episodes=2, fallen_episodes=1, unreachable_episodes=0)
    metrics = json.dumps({**progress, "wall_seconds": 12.}) + "\n"
    outcomes = [dict(object_id="test_cube", scale=1., episodes=3, successful_episodes=1,
                     fallen_episodes=1, unreachable_episodes=0)]
    (tmp_path / "metrics.jsonl").write_text(metrics)
    (tmp_path / "per_variant_training_outcomes.json").write_text(json.dumps(outcomes))
    return progress, metrics, outcomes, [SimpleNamespace(object_id="test_cube", scale=1.)]


def test_resume_keeps_history_and_rejects_newer_or_incomplete_counters(tmp_path):
    progress, metrics, outcomes, variants = history_fixture(tmp_path)
    restored = load_training_history(tmp_path / "latest.pt", progress, variants)
    assert restored == (metrics, outcomes, 12.)
    older = {**progress, "iterations": 1}
    with pytest.raises(ValueError, match="metrics do not match"):
        load_training_history(tmp_path / "teacher_000001.pt", older, variants)
    changed = copy.deepcopy(outcomes)
    changed[0]["episodes"] += 1
    (tmp_path / "per_variant_training_outcomes.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="outcomes do not match"):
        load_training_history(tmp_path / "latest.pt", progress, variants)
    (tmp_path / "per_variant_training_outcomes.json").write_text(json.dumps(outcomes))
    with pytest.raises(ValueError, match="variants differ"):
        load_training_history(tmp_path / "latest.pt", progress,
                              [SimpleNamespace(object_id="other", scale=1.)])
    (tmp_path / "metrics.jsonl").write_text(metrics.rstrip())
    with pytest.raises(ValueError, match="metrics do not match"):
        load_training_history(tmp_path / "latest.pt", progress, variants)
