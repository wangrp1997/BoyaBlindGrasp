"""Summarize same-source object rest across MuJoCo CPU/Warp and Isaac."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_pose_settling import evaluate

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.settling import Settling
from boya_blind_grasp.task import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "script_at_run.py").write_bytes(Path(__file__).read_bytes())
    source = Path("runs/remaining_reset_trace_support_4096_20261024")
    cpu = Path("runs/remaining_reset_full_cpu_20261024")
    native = Path("runs/isaac_matched_rest_gpu_v2_20261025")
    inputs = Path("runs/isaac_matched_inputs_20261025")
    native_report = json.loads((native / "report.json").read_text())
    manifest = json.loads((inputs / "manifest.json").read_text())
    settings = Settling.from_task(load_config()["task"])
    warp = np.load(source / "object_motion_1ms.npy", mmap_mode="r")
    rows = []
    evidence = {}
    for i, case in enumerate(manifest["cases"]):
        world = case["world"]
        with np.load(inputs / case["asset"]) as data:
            source_pose = data["initial_qpos"]
            mass = float(data["mass"])
        with np.load(cpu / f"world_{world}.npz") as data:
            cpu_states = data["cpu"]
        with np.load(native / f"world{world}.npz") as data:
            native_states = data["states"]
        warp_states = np.asarray(warp[:, world])
        native_row = next(c for c in native_report["cases"] if c["world"] == world)
        np.testing.assert_array_equal(cpu_states[0, :7], source_pose)
        np.testing.assert_array_equal(warp_states[0, :7], source_pose)
        np.testing.assert_allclose(
            native_states[0, :3],
            source_pose[:3] + np.array(native_report["per_case_translations_m"][i]),
            atol=5e-7,
            rtol=0,
        )
        backend_rows = {}
        for name, states in [
            ("mujoco_cpu", cpu_states),
            ("mujoco_warp_support_v1", warp_states),
            ("isaac_matched_gpu", native_states),
        ]:
            result = evaluate(states[:, None, :], 0.001, settings)["per_world"][0]
            tail = states[-1001:]
            result["last_second_position_excursion_mm"] = float(
                np.linalg.norm(tail[:, :3] - tail[0, :3], axis=-1).max() * 1000
            )
            backend_rows[name] = result
        assert backend_rows["isaac_matched_gpu"]["accepted"] == native_row["pose_window_accepted"]
        rows.append(
            dict(
                world=world,
                object_id=case["object_id"],
                scale=case["scale"],
                mass_kg=mass,
                backends=backend_rows,
            )
        )
        for path in [
            inputs / case["asset"],
            cpu / f"world_{world}.npz",
            native / f"world{world}.npz",
        ]:
            evidence[str(path)] = sha256(path)
    report = dict(
        settings=settings.__dict__,
        results=rows,
        script_sha256=sha256(__file__),
        source_report_sha256=sha256(source / "report.json"),
        cpu_report_sha256=sha256(cpu / "report.json"),
        native_report_sha256=sha256(native / "report.json"),
        native_complete=native_report["complete"],
        native_box_control=next(c for c in native_report["cases"] if c["world"] == "box_control"),
        native_geometry_within_20um=native_report["native_geometry_within_20um"],
        native_measurement_wall_s=native_report["measurement_wall_s"],
        native_cooking_audit=json.loads((native / "native_audit.json").read_text()),
        artifact_sha256=evidence,
        limitations=[
            "Five selected failure initial states; not all YCB, no random success rate",
            "Isaac compound cooked geometry differs by up to about .07 mm",
            "No grasp execution or policy throughput comparison performed",
            "Native support-force readback remains anomalous",
            "Only dimensions, height, mass, inertia, pose, dt, effective gravity "
            "and sliding friction matched",
        ],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            [
                {
                    **{k: v for k, v in row.items() if k != "backends"},
                    "backends": {
                        name: dict(
                            accepted=v["accepted"],
                            last_second_mm=v["last_second_position_excursion_mm"],
                        )
                        for name, v in row["backends"].items()
                    },
                }
                for row in rows
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
