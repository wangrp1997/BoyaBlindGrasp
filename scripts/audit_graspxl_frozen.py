"""Audit frozen teacher traces and the independent GraspXL asset preparation."""

import argparse
import json
from pathlib import Path

import numpy as np

from boya_blind_grasp.training_dashboard import atomic_json
from scripts import audit_ycb_frozen_evaluation as rollout_audit
from scripts import evaluate_ycb_frozen as core
from scripts.evaluate_graspxl_frozen import validate_protocol


def audit(root):
    protocol = json.loads((root / "protocol.json").read_text())
    trials = json.loads((root / "trials.json").read_text())
    validate_protocol(root, protocol, trials)
    rollout_audit.validate_protocol = validate_protocol
    report = rollout_audit.audit(root)
    for key in ["pilot_controls_bitwise_equal", "pilot_randomized_poses_differ"]:
        report.pop(key)
    assets_checked = 0
    for trial in trials:
        completed = root / "completed" / (trial["trial_id"] + ".json")
        if not completed.exists():
            continue
        result = core.existing_result(completed, trial, protocol)
        if result["status"] != "valid":
            continue
        destination = root / "assets" / trial["object_id"]
        path = destination / "prepared.json"
        assert core.digest(path) == result["asset_receipt_sha256"]
        receipt = json.loads(path.read_text())
        assert receipt["protocol_sha256"] == protocol["identity_sha256"]
        assert receipt["source_mesh_sha256"] == trial["mesh_sha256"]
        for name, expected in receipt["files_sha256"].items():
            assert core.digest(destination / name) == expected
        support = receipt["support"]
        assert support["observed_stable_seconds"] >= 4.0
        assert support["maximum_window_position_excursion_m"] <= 0.0005 + 1e-12
        assert support["maximum_window_rotation_excursion_rad"] <= np.deg2rad(0.5) + 1e-9
        assert support["object_table_contacts"] > 0
        assert result["asset_validation"]["checkpoint_physics_and_interface_compatible"]
        assets_checked += 1
    assert assets_checked == report["valid_traces_replayed"]
    report.update(
        dataset="graspxl",
        valid_assets_checked=assets_checked,
        preparation_is_separate_from_policy_evaluation=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve())
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
