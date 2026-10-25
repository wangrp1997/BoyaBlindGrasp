"""Run fixed upstream Shadow examples through the native six-force protocol.

The original MjHO and fcMocapEval simulation method execute unchanged. Analytic
metrics and the Hydra batch launcher are not needed for this simulation check.
This reference uses its original embodiment; it is not a Boya policy result.
"""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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

    method_path = root / "source/src/task/eval_func/fc_mocap.py"
    tree = ast.parse(method_path.read_text(), filename=str(method_path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    namespace = {"BaseEval": object, "np": np, "np_get_delta_qpos": np_get_delta_qpos}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(method_path), "exec"), namespace)
    evaluator_type = namespace[cls.name]
    report = {
        "repository": "JYChen18/DexGraspBench",
        "commit": "d9ea6cf282de1f463c20fa54b4f68d7025bad40e",
        "scope": __doc__, "mujoco_version": mujoco.__version__,
        "script_sha256": digest(__file__), "protocol_source_sha256": digest(method_path),
        "compatibility": "Initial contact precheck reads native contacts directly; "
        "avoids array body-id binding error in upstream get_contact_info",
        "limits": {"translation_m": 0.05, "rotation_deg": 15, "force_N": 1,
                   "directions": 6, "hold_seconds_per_direction": 2},
        "results": [],
    }
    for sample in sorted((root / "source/output").rglob("0.npy")):
        grasp = np.load(sample, allow_pickle=True).item()
        object_id = sample.parent.parent.name
        asset = root / "assets/DGN_2k/processed_data" / object_id
        info = json.loads((asset / "info/simplified.json").read_text())
        coef = info["mass"] / (info["density"] * info["scale"] ** 3)
        scene = MjHO(obj_path=str(asset), obj_scale=grasp["obj_scale"],
                     obj_density=0.1 / (coef * grasp["obj_scale"] ** 3),
                     hand_xml_path=str(root / "source/assets/hand/shadow/right_hand.xml"),
                     hand_mocap=True, exclude_table_contact=None,
                     friction_coef=[0.6, 0.02], has_floor_z0=False)
        # Scalar body IDs avoid the upstream helper's array-to-int binding issue.
        # In the floor-free model every generated pair is hand/hand or hand/object.
        scene.reset_pose_qpos(grasp["pregrasp_qpos"], grasp["obj_pose"])
        penetration = min((float(c.dist) for c in scene.data.contact), default=0)
        reference = scene.get_obj_pose().copy()
        directions, states = [], []
        active = None
        original_set = scene.set_ext_force_on_obj
        original_step = scene.control_hand_step
        original_reset = scene.reset_pose_qpos

        def reset(hand_qpos, obj_pose):
            nonlocal active
            active = None
            return original_reset(hand_qpos, obj_pose)

        def set_force(force):
            nonlocal active
            original_set(force)
            active = {"force_N_Nm": np.asarray(force).tolist(),
                      "start_time": float(scene.data.time), "hold_seconds": 0,
                      "maximum_translation_m": 0, "maximum_rotation_deg": 0,
                      "all_native_samples_pass": True}
            directions.append(active)

        def step(step_inner):
            original_step(step_inner)
            states.append(np.r_[scene.data.time, scene.data.qpos, scene.data.qvel,
                                scene.data.xfrc_applied[-1]])
            if active is not None:
                position, angle = np_get_delta_qpos(reference, scene.get_obj_pose())
                active["hold_seconds"] = float(scene.data.time - active["start_time"])
                active["maximum_translation_m"] = max(active["maximum_translation_m"],
                                                       float(position))
                active["maximum_rotation_deg"] = max(active["maximum_rotation_deg"],
                                                       float(angle))
                active["all_native_samples_pass"] &= bool(position < 0.05 and angle < 15)

        scene.reset_pose_qpos, scene.set_ext_force_on_obj, scene.control_hand_step = (
            reset, set_force, step)
        evaluator = evaluator_type()
        evaluator.mj_ho, evaluator.grasp_data = scene, grasp
        evaluator.configs = SimpleNamespace(task=SimpleNamespace(
            obj_mass=0.1, simulation_metrics=SimpleNamespace(trans_thre=0.05, angle_thre=15)))
        if penetration >= -0.01:
            evaluator._simulate_under_extforce_details(reference)
        success = bool(penetration >= -0.01 and len(directions) == 6
                       and all(r["hold_seconds"] >= 2 - 1e-8 and r["all_native_samples_pass"]
                               for r in directions))
        row = {"object_id": object_id, "scale": float(grasp["obj_scale"]),
               "pregrasp_min_contact_distance_m": float(penetration),
               "sample_sha256": digest(sample), "success": success, "directions": directions}
        report["results"].append(row)
        if states:
            np.save(args.output / f"{object_id}_states.npy", np.asarray(states))
        print(json.dumps(row), flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
