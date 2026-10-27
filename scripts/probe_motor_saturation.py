"""Isolate native motor saturation after a velocity impulse, without contacts.

Deliberately tiny rotors are numerical stress cases, not measured Boya motors.
Uncapped motors are included only to diagnose linearized damping at saturation.
Their braking torque is not a physically admissible repair for the hand.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.warp_backend import WarpPhysics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for torque_cap in (10.0, 0.0):
        xml = f'''<mujoco><option timestep=".0005" integrator="discrete" gravity="0 0 0"/>
        <worldbody><body><joint name="j" axis="0 0 1"/>
        <geom type="sphere" size=".01" mass=".01"/></body></worldbody>
        <actuator><dcmotor joint="j" ctrlrange="-.95 .95" nominal="1 10 3.14"
        saturation="{torque_cap} 0 0"/></actuator></mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        for initial_speed in (0.0, 10.0):
            cpu = mujoco.MjData(model)
            cpu.qvel[:] = initial_speed
            mujoco.mj_forward(model, cpu)
            gpu = WarpPhysics(model, cpu, worlds=1)
            speeds, forces = {"cpu": [], "warp": []}, {"cpu": [], "warp": []}
            for _ in range(100):
                mujoco.mj_step(model, cpu)
                gpu.step()
                speeds["cpu"].append(float(cpu.qvel[0]))
                speeds["warp"].append(float(gpu.data.qvel.numpy()[0, 0]))
                forces["cpu"].append(float(cpu.actuator_force[0]))
                forces["warp"].append(float(gpu.data.actuator_force.numpy()[0, 0]))
            key = f"cap_{torque_cap:g}_initial_{initial_speed:g}"
            (args.output / (key + ".xml")).write_text(xml)
            np.savez_compressed(args.output / (key + ".npz"),
                                **{k + "_speed": v for k, v in speeds.items()},
                                **{k + "_torque": v for k, v in forces.items()})
            results.append({
                "torque_cap_nm": torque_cap if torque_cap else None,
                "initial_speed_rad_s": initial_speed,
                "max_cpu_warp_speed_difference": float(np.max(
                    abs(np.array(speeds["cpu"]) - np.array(speeds["warp"]))
                )),
                "backends": {backend: {
                    "peak_speed_rad_s": float(np.max(abs(np.array(values)))),
                    "final_speed_rad_s": values[-1],
                    "peak_torque_nm": float(np.max(abs(np.array(forces[backend])))),
                } for backend, values in speeds.items()},
            })
    report = {"kind": "native_motor_saturation_stress_probe", "trained_policy": False,
              "mujoco_version": mujoco.__version__, "script_sha256": sha256(Path(__file__)),
              "physics_dt": 0.0005, "contacts": False, "actual_state_clipped": False,
              "scope": "tiny free rotor, uncalibrated; uncapped braking is diagnostic only",
              "cases": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
