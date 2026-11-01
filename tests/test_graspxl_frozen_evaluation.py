"""Unseen-object preparation must preserve sources, dynamics and error accounting."""

import copy
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from scripts import evaluate_graspxl_frozen as evaluation
from scripts import evaluate_ycb_frozen as core


def test_fixed_support_search_is_deterministic_and_does_not_duplicate_quaternions():
    first = np.array(evaluation.orientation_candidates())
    second = np.array(evaluation.orientation_candidates())
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1)
    assert len(first) == 7
    assert np.max(abs(first @ first.T - np.eye(7))) < 1


def test_real_dynamics_support_preparation_keeps_original_mesh_and_inertia(object_bank, tmp_path):
    manifest = json.loads((tmp_path / "ycb/manifest.json").read_text())
    original = tmp_path / "ycb" / manifest["objects"][0]["mesh"]
    root = tmp_path / "graspxl"
    root.mkdir()
    mesh = root / "fixture.obj"
    shutil.copy2(original, mesh)
    source_hash = core.digest(original)
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                objects=[
                    dict(
                        id="large_fixture",
                        mesh="fixture.obj",
                        mesh_sha256=source_hash,
                        files_sha256={},
                    )
                ]
            )
        )
    )
    proxy = root / "proxies.json"
    proxy.write_text(
        json.dumps(
            dict(
                mode="coacd_v1",
                original_dataset_modified=False,
                objects=[
                    dict(
                        object_id="large_fixture",
                        source_sha256=source_hash,
                        source_coordinates=True,
                        pieces=[dict(file="fixture.obj", sha256=source_hash)],
                    )
                ],
            )
        )
    )
    config = copy.deepcopy(object_bank.config)
    config["objects"].update(
        collision_representation="coacd_v1", collision_proxy_manifest=str(proxy)
    )
    config["task"].update(spawn_orientation="mesh_frame", settle_mode="fixed", settle_seconds=0.0)
    original_task = copy.deepcopy(config["task"])
    original_task.update(
        settle_mode="pose_window_v1",
        settle_seconds=0.2,
        settle_max_seconds=5.0,
        settle_pose_window_seconds=2.0,
        settle_position_tolerance=0.0005,
        settle_rotation_tolerance=float(np.deg2rad(0.5)),
    )
    bank = ObjectBank(
        tmp_path, config, object_ids=["large_fixture"], scales=[1.0], dataset="graspxl"
    )
    env = PaperTaskEnv(bank, evaluation=True)
    mass = env.model.body_mass[env.index.object_body]
    inertia = env.model.body_inertia[env.index.object_body].copy()
    result = evaluation.find_support(env, original_task, 8.0)
    assert result["observed_stable_seconds"] >= 4.0
    assert result["object_table_contacts"] > 0
    assert result["maximum_window_position_excursion_m"] <= 0.0005
    assert result["maximum_window_rotation_excursion_rad"] <= np.deg2rad(0.5)
    assert env.model.body_mass[env.index.object_body] == mass
    np.testing.assert_array_equal(env.model.body_inertia[env.index.object_body], inertia)
    assert core.digest(mesh) == core.digest(original) == source_hash
    assert np.isfinite(result["final_velocity"]).all()
    assert (
        env.elapsed == env.physics_steps == 0
    )  # Offline integration never counts as a policy trial.
    assert env.data.time >= 4.0 - 1e-9


def test_continuously_moving_initialization_is_rejected_without_clipping_velocity(monkeypatch):
    class MovingEnvironment:
        index = SimpleNamespace(object_qpos=0, object_dof=0)
        model = SimpleNamespace(
            geom=lambda name: SimpleNamespace(id=0),
            geom_pos=np.array([[0.0, 0.0, 0.6]]),
            geom_size=np.array([[1.0, 1.0, 0.0]]),
        )
        data = SimpleNamespace(qpos=np.array([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0]), qvel=np.ones(6))
        bank = SimpleNamespace(
            proxies=SimpleNamespace(support_vertices=[np.zeros((1, 3))], geoms=[1])
        )

        def reset(self, **kwargs):
            self.data.qpos[:] = [0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0]

    def move(model, data):
        data.qpos[0] += 0.01

    monkeypatch.setattr(evaluation.mujoco, "mj_step", move)
    monkeypatch.setattr(evaluation.mujoco, "mj_forward", lambda *args: None)
    task = dict(
        settle_mode="pose_window_v1",
        settle_seconds=0.2,
        settle_max_seconds=5.0,
        settle_pose_window_seconds=2.0,
        settle_position_tolerance=0.0005,
        settle_rotation_tolerance=float(np.deg2rad(0.5)),
        physics_dt=0.0005,
        spawn_xy=[0.0, 0.0],
    )
    env = MovingEnvironment()
    with pytest.raises(ResetNotSettledError, match="No stable table support"):
        evaluation.find_support(env, task, 0.001)
    np.testing.assert_array_equal(env.data.qvel, np.ones(6))


def test_errors_keep_their_slots_and_valid_rate_differs_from_confirmed_list_coverage(tmp_path):
    (tmp_path / "phases").mkdir()
    protocol = dict(
        objects=["large_a", "medium_b", "small_c"],
        scales=[1.0],
        repeats=1,
        checkpoint_progress=dict(iterations=2000),
        identity_sha256="protocol",
    )
    trials = core.trials_for(protocol["objects"], [1.0], 1, 0)
    for trial, group in zip(trials, ["large", "medium", "small"], strict=True):
        trial["size_group"] = group
    records = [
        dict(**t, status=status, success=success)
        for t, status, success in zip(
            trials, ["valid", "valid", "initialization_error"], [True, False, None], strict=True
        )
    ]
    result = evaluation.publish(tmp_path, protocol, trials, records, "complete", 0.0)
    assert (result["planned"], result["completed"], result["valid"], result["errors"]) == (
        3,
        3,
        2,
        1,
    )
    assert result["window_success_rate"] == 0.5
    assert result["confirmed_success_fraction_of_predeclared_list"] == 1 / 3
    assert result["error_types"] == {"initialization_error": 1}
    small = result["per_size_group"][0]
    assert (small["planned"], small["completed"], small["valid"], small["errors"]) == (1, 1, 0, 1)


@pytest.mark.parametrize("tamper", ["tool", "source", "seed"])
def test_native_tool_and_unseen_source_are_bound_to_the_evaluation_protocol(tmp_path, tamper):
    public = tmp_path / "data/graspxl"
    public.mkdir(parents=True)
    (public / "manifest.json").write_text("source")
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "native.so").write_text("native algorithm")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "task.py").write_text("physics")
    (tmp_path / "teacher.pt").write_text("frozen weights")
    trials = core.trials_for(["large_a"], [1.0], 1, 0)
    protocol = dict(
        frozen_files_sha256={"teacher.pt": core.digest(tmp_path / "teacher.pt")},
        runtime_root=str(runtime),
        runtime_files_sha256={"task.py": core.digest(runtime / "task.py")},
        tool_path=str(tool),
        tool_files_sha256={"native.so": core.digest(tool / "native.so")},
        data_root=str(public.parent),
        dataset_manifest_sha256=core.digest(public / "manifest.json"),
        trials_sha256=core.json_digest(trials),
    )
    protocol["identity_sha256"] = core.json_digest(protocol)
    evaluation.validate_protocol(tmp_path, protocol, trials)
    if tamper == "tool":
        (tool / "native.so").write_text("different algorithm")
    elif tamper == "source":
        (public / "manifest.json").write_text("different objects")
    else:
        trials[0]["seed"] += 1
    with pytest.raises(ValueError, match="changed"):
        evaluation.validate_protocol(tmp_path, protocol, trials)
