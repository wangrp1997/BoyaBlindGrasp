import json
from pathlib import Path

import pytest

from scripts import guard_student_evaluation_records as guard


def setup_receipts(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    protocol = dict(identity_sha256="protocol", checkpoint_sha256="checkpoint",
                    frozen_files_sha256={}, dataset="ycb")
    (out / "protocol.json").write_text(json.dumps(protocol))
    trial = dict(trial_id="one", seed=17)
    (out / "trials.json").write_text(json.dumps([trial]))
    result = dict(**trial, protocol_sha256="protocol", checkpoint_sha256="checkpoint",
                  status="valid", success=False)
    completed = out / "completed/one.json"
    completed.parent.mkdir()
    data = json.dumps(result).encode()
    completed.write_bytes(b"\0" * len(data))
    mirror = out / "episodes/one/result.json"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(data)
    item = dict(key="ycb_A", output=str(out))
    return item, completed, mirror, data


def test_failed_trace_verification_preserves_damaged_record(monkeypatch, tmp_path):
    item, damaged, mirror, _ = setup_receipts(tmp_path)
    before = damaged.read_bytes()

    def audit(*_):
        raise ValueError("student action does not replay")

    monkeypatch.setattr(guard, "audit_command", audit)
    with pytest.raises(ValueError, match="does not replay"):
        guard.restore(item, "one", damaged, mirror, tmp_path)
    assert damaged.read_bytes() == before
    assert len(list((tmp_path / "record_repairs").glob("*/original_nul_bytes.bin"))) == 1


def test_verified_mirror_restores_exact_bytes_and_retains_original(monkeypatch, tmp_path):
    item, damaged, mirror, expected = setup_receipts(tmp_path)
    monkeypatch.setattr(guard, "audit_command", lambda *_: dict(
        valid_traces_replayed=1, model_unchanged=True))
    receipt = guard.restore(item, "one", damaged, mirror, tmp_path)
    assert damaged.read_bytes() == expected == mirror.read_bytes()
    assert receipt["exact_mirror_bytes_restored"] and receipt["no_simulation_rerun"]
    assert Path(receipt["evidence"], "original_nul_bytes.bin").read_bytes() == b"\0" * len(expected)


def test_two_damaged_copies_are_never_reconstructed(tmp_path):
    item, _, mirror, expected = setup_receipts(tmp_path)
    mirror.write_bytes(b"\0" * len(expected))
    with pytest.raises(ValueError, match="Neither receipt copy"):
        guard.scan(dict(runs=[item]), tmp_path)


@pytest.mark.parametrize("problem", ["non_nul", "wrong_checkpoint"])
def test_unknown_damage_or_wrong_mirror_is_rejected(tmp_path, problem):
    item, damaged, mirror, _ = setup_receipts(tmp_path)
    if problem == "non_nul":
        damaged.write_bytes(b"truncated")
    else:
        result = json.loads(mirror.read_text())
        result["checkpoint_sha256"] = "another"
        mirror.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        guard.restore(item, "one", damaged, mirror, tmp_path)
