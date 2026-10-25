"""Execute original UR10e/Shadow tabletop trajectories in CPU MuJoCo.

Calls upstream tabletopArmEval simulation verbatim. A separate two-second hold
is reported in addition to its original endpoint metric. No Boya policy claim.
"""

import argparse
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from run_dexgraspbench_reference import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("downloads/dexgraspbench_rest_20261024"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "source/src"))
    from util.hand_util import MjHO
    from util.rot_util import np_get_delta_qpos

    source = root / "source/src/task/eval_func/tabletop_arm.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    namespace = {"BaseEval": object, "np": np}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    report = {"scope": __doc__, "repository_commit": "d9ea6cf282de1f463c20fa54b4f68d7025bad40e",
              "mujoco_version": mujoco.__version__, "grasp_index": 0,
              "script_sha256": digest(__file__), "protocol_sha256": digest(source), "results": []}
    for sample in sorted((root / "ur10_samples").glob("*.npy")):
        collected = np.load(sample, allow_pickle=True).item()
        grasp = {k: (v if "obj" in k else v[0]) for k, v in collected.items()}
        object_id = sample.name.split("__", 1)[0]
        asset = root / "assets/DGN_2k/processed_data" / object_id
        info = json.loads((asset / "info/simplified.json").read_text())
        coefficient = info["mass"] / (info["density"] * info["scale"] ** 3)
        scene = MjHO(obj_path=str(asset), obj_scale=grasp["obj_scale"],
                     obj_density=0.1 / (coefficient * grasp["obj_scale"] ** 3),
                     hand_xml_path=str(root / "source/assets/hand/ur10e_shadow/right.xml"),
                     hand_mocap=False, exclude_table_contact=["shoulder_link"],
                     friction_coef=[0.6, 0.02], has_floor_z0=True)
        scene.reset_pose_qpos(grasp["approach_qpos"][0], grasp["obj_pose"])
        reference = scene.get_obj_pose().copy()
        goal = reference.copy()
        goal[2] += 0.1
        states, stages = [], []
        phase = "approach"
        calls = 0
        original_interp, original_step = scene.control_hand_with_interp, scene.control_hand_step
        approach_calls = len(grasp["approach_qpos"]) - 1

        def step(step_inner):
            original_step(step_inner)
            states.append({"time": float(scene.data.time), "phase": phase,
                           "qpos": scene.data.qpos.copy(), "qvel": scene.data.qvel.copy(),
                           "object": scene.get_obj_pose().copy()})

        def interpolate(*positional, **kwargs):
            nonlocal phase, calls
            phase = "approach" if calls < approach_calls else (
                "pregrasp", "grasp", "squeeze", "lift")[calls - approach_calls]
            original_interp(*positional, **kwargs)
            stages.append({"phase": phase, "time": float(scene.data.time),
                           "object_height_above_initial_m": float(scene.get_obj_pose()[2]
                                                                    - reference[2])})
            calls += 1

        scene.control_hand_step, scene.control_hand_with_interp = step, interpolate
        evaluator = namespace[cls.name]()
        evaluator.mj_ho, evaluator.grasp_data = scene, grasp
        evaluator.configs = SimpleNamespace(task=SimpleNamespace(obj_mass=0.1))
        evaluator._simulate_under_extforce_details(goal)
        distance, angle = np_get_delta_qpos(goal, scene.get_obj_pose())
        native_success = bool(distance < 0.05 and angle < 15)
        native_height = float(scene.get_obj_pose()[2] - reference[2])
        phase = "hold"
        hold_success = native_success
        hold_heights = []
        for _ in range(10):
            scene.control_hand_step(step_inner=50)
            distance, angle = np_get_delta_qpos(goal, scene.get_obj_pose())
            hold_success &= bool(distance < 0.05 and angle < 15)
            hold_heights.append(float(scene.get_obj_pose()[2] - reference[2]))
        out = args.output / object_id
        out.mkdir()
        np.savez_compressed(out / "trajectory.npz",
                            **{key: np.array([row[key] for row in states]) for key in states[0]})
        if not report["results"]:
            mujoco.mj_saveModel(scene.model, str(out / "model.mjb"), None)
        row = {"object_id": object_id, "scale": float(grasp["obj_scale"]),
               "sample_sha256": digest(sample), "grasp_index": 0,
               "native_endpoint_success": native_success, "native_lift_m": native_height,
               "extra_hold_seconds": 2.0, "extra_hold_success": hold_success,
               "extra_hold_minimum_lift_m": min(hold_heights), "stages": stages,
               "object_downward_force_N": 1.0, "original_global_gravity_disabled": True}
        report["results"].append(row)
        print(json.dumps(row), flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
