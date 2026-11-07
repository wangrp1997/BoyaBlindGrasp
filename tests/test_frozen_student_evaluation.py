"""Check deployable input equivalence, strict compatibility and saved trace audits."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from boya_blind_grasp.fingertip_force import StudentObservations, observation_contract
from boya_blind_grasp.networks import Teacher
from boya_blind_grasp.observations import JointHistory
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.student_distillation import DistilledStudent
from scripts import evaluate_students_frozen as evaluation


@pytest.mark.parametrize("mode", ["proprio", "fingertip_force", "force_only"])
def test_inputs_match_training_history_and_saved_sample_reconstruction(monkeypatch, mode):
    history = JointHistory()
    history.reset(np.arange(16) / 100, np.arange(16) / 90)
    force = np.arange(15, dtype=np.float32).reshape(5, 3)
    env = SimpleNamespace(history=history, model=None, data=None)
    monkeypatch.setattr(evaluation, "cpu_fingertip_force", lambda *_: force.copy())
    actual = evaluation.EvaluationObservations(env, observation_contract(mode))
    training_env = SimpleNamespace(worlds=1, device=torch.device("cpu"))
    training = StudentObservations(training_env, mode)
    training.force_history[:] = torch.from_numpy(force.reshape(1, 1, 15)) / 10
    if mode == "proprio":
        training.force_history.zero_()
    initial = dict(finger_q=list(history.positions[-1]),
                   finger_qcmd=list(history.positions[-1] - history.errors[-1]),
                   force_n=actual.force_n.tolist())
    samples, features = [], []
    for step in range(9):
        obs = dict(student=torch.from_numpy(history.observation()[None]),
                   teacher=torch.full((1, 123), float("nan")))
        # Identical float32 layout, scale and oldest-to-newest ordering.
        np.testing.assert_array_equal(actual.feature(), training.augment(obs)["student_policy"][0])
        features.append(actual.feature().copy())
        q = np.arange(16) / (100 + step)
        command = np.arange(16) / (120 + step)
        history.append(q, command)
        force += 0.1234567
        actual.advance()
        training.force_history.copy_(torch.roll(training.force_history, -1, dims=1))
        if mode != "proprio":
            training.force_history[:, -1] = torch.from_numpy(force.reshape(1, 15)) / 10
        samples.append(dict(time=step, finger_q=q, finger_qcmd=command,
                            force_n=actual.force_n.copy()))
    data = {k: np.asarray([r[k] for r in samples]) for k in samples[0]}
    rebuilt = evaluation.expected_features(data, initial, actual.contract)
    np.testing.assert_array_equal(rebuilt, features)


def checkpoints(mode="proprio"):
    teacher = dict(kind="teacher", progress=dict(iterations=2000),
                   configuration=dict(task=dict(physics_dt=.0005), prior=dict(path="old.npz")),
                   assets=dict(fingerprint="path1", drive="velocity"),
                   interface=dict(contact_links=21),
                   prior=dict(mode="retargeted_pca", beta=.5, mean=np.zeros(16),
                              basis=np.eye(16)[:6]))
    contract = observation_contract(mode)
    student = copy.deepcopy(teacher)
    student.update(kind="student", teacher_sha256="teacherhash", observation_contract=contract,
                   model=DistilledStudent(contract["input_size"]).state_dict(),
                   interface=dict(contact_links=21, actions=17,
                                  finger_joints=list(FINGER_JOINTS),
                                  student_input=contract["input_size"]))
    student["configuration"]["prior"]["path"] = "copy.npz"
    student["assets"]["fingerprint"] = "path2"
    return student, teacher


@pytest.mark.parametrize("mode", ["proprio", "fingertip_force", "force_only"])
def test_checkpoint_contract_accepts_all_three_students_but_never_builds_teacher(monkeypatch, mode):
    student, teacher = checkpoints(mode)
    monkeypatch.setattr(Teacher, "__init__", lambda *_: pytest.fail("teacher network constructed"))
    assert evaluation.checkpoint_contract(student, teacher, "teacherhash")[
        "teacher_network_never_constructed"]


@pytest.mark.parametrize(
    "part", ["physics", "assets", "teacher", "prior", "observation", "progress"])
def test_contract_rejects_incompatible_source_or_physics_or_sensor(part):
    student, teacher = checkpoints("force_only")
    if part == "physics":
        student["configuration"]["task"]["physics_dt"] = .001
    elif part == "assets":
        student["assets"]["drive"] = "motor"
    elif part == "teacher":
        student["teacher_sha256"] = "wrong"
    elif part == "prior":
        student["prior"]["mean"][0] = .1
    elif part == "observation":
        student["observation_contract"]["force"]["sampling"] = "wrong"
    else:
        student["progress"]["iterations"] = 1999
    with pytest.raises(ValueError):
        evaluation.checkpoint_contract(student, teacher, "teacherhash")


def test_compiled_model_proof_requires_fingerprints_and_identical_fields(tmp_path):
    import json

    student, teacher = checkpoints()
    paths = []
    for fp in ("path1", "path2"):
        path = tmp_path / (fp + ".json")
        path.write_text(json.dumps(dict(asset_fingerprint=fp, fields={"x": {"scalar": 1}},
                                        options={"dt": .0005},
                                        workspace_normalized_xml_sha256="equal")))
        paths.append(path)
    assert evaluation.verify_compiled_models(paths, student, teacher)["fields_checked"] == 1
    with pytest.raises(ValueError, match="fingerprints"):
        evaluation.verify_compiled_models(paths[:1], student, teacher)
    report = json.loads(paths[0].read_text())
    report["options"]["dt"] = .001
    paths[0].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="models differ"):
        evaluation.verify_compiled_models(paths, student, teacher)


def test_missing_reused_assets_never_launches_new_preparation(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation.core, "WORKER", {"root": tmp_path})
    monkeypatch.setattr(evaluation, "ORIGINAL_PREPARE_ASSETS",
                        lambda *_: pytest.fail("new geometry prepared"))
    with pytest.raises(ValueError, match="regeneration is forbidden"):
        evaluation.reused_assets(dict(object_id="missing"))
