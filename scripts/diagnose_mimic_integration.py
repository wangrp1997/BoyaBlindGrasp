"""Compare forward constraint acceleration and actual integration at one saved pose.

Selects the largest mimic discrepancy within an existing full-world snapshot.
All cases start from the same saved qpos/qvel/ctrl/forces and physical model.
This is a one-step diagnostic, not a fresh-reset grasp success evaluation.
"""

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import (
    MIMIC_JOINTS,
    configure_integrator,
    configure_mimic_constraints,
)
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv
from boya_blind_grasp.visualization import set_recorded_object_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.capture / "configuration.json"
    config = json.loads(config_path.read_text())
    assets_path = args.capture / "assets.json"
    assets = json.loads(assets_path.read_text())
    snapshot = args.capture / "surface_peak_snapshot.npz"
    first = assets["objects"][0]
    addresses = ObjectBank(
        args.data_root, config, object_ids=[first["id"]], scales=[first["scale"]]
    )
    pairs = [
        (
            int(addresses.model.joint(c).qposadr[0]),
            int(addresses.model.joint(p).qposadr[0]),
            int(addresses.model.joint(c).dofadr[0]),
            int(addresses.model.joint(p).dofadr[0]),
        )
        for c, p in MIMIC_JOINTS
    ]
    with np.load(snapshot) as saved:
        qpos = saved["data.qpos"]
        errors = np.stack([abs(qpos[:, c] - qpos[:, p]) for c, p, _, _ in pairs], axis=1)
        world, pair = np.unravel_index(errors.argmax(), errors.shape)
        item = assets["objects"][int(saved["task.variant_index"][world])]
        bank = ObjectBank(args.data_root, config, object_ids=[item["id"]], scales=[item["scale"]])
        base = PaperTaskEnv(bank, evaluation=True).model
        for key in saved.files:
            if key.startswith("model.") and key not in ("model.geom_dataid", "model.geom_matid"):
                field = getattr(base, key.split(".", 1)[1])
                field[:] = saved[key][world].reshape(field.shape)
        set_recorded_object_geometry(base, bank.object_geoms, bank.variants[0])
        initial = {
            name: saved["data." + name][world].copy()
            for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
        }
    report = {
        "scope": __doc__,
        "world": int(world),
        "object": item,
        "pair": MIMIC_JOINTS[pair],
        "initial_error_rad": float(errors[world, pair]),
        "source_sha256": {
            p.name: sha256(p) for p in (snapshot, config_path, assets_path, Path(__file__))
        },
        "cases": {},
    }
    for name, integrator, constraint in (
        ("source", "implicitfast", "urdf_soft_v1"),
        ("rigid_only", "implicitfast", "rigid_ratio_v1"),
        ("discrete_rigid", "discrete", "rigid_ratio_v1"),
    ):
        model = copy.copy(base)
        configure_integrator(model, {"integrator": integrator})
        configure_mimic_constraints(model, {"mimic_constraint_mode": constraint})
        data = mujoco.MjData(model)
        for field, value in initial.items():
            getattr(data, field)[:] = value
        mujoco.mj_forward(model, data)
        child, parent, cdof, pdof = pairs[pair]
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        jacobian = np.zeros(model.nv)
        jacobian[cdof], jacobian[pdof] = 1, -1
        effective = 1 / (jacobian @ np.linalg.solve(mass, jacobian))
        implicit = 1 / (
            jacobian
            @ np.linalg.solve(mass + model.opt.timestep * np.diag(model.dof_damping), jacobian)
        )
        before, predicted = data.qvel.copy(), data.qacc.copy()
        mujoco.mj_step(model, data)
        actual = (data.qvel - before) / model.opt.timestep
        report["cases"][name] = {
            "relative_acceleration_forward_rad_s2": float(jacobian @ predicted),
            "relative_acceleration_integrated_rad_s2": float(jacobian @ actual),
            "effective_inertia_kg_m2": float(effective),
            "implicit_damping_effective_inertia": float(implicit),
            "inertia_ratio": float(implicit / effective),
            "initial_relative_velocity_rad_s": float(jacobian @ before),
            "resulting_error_rad": float(data.qpos[child] - data.qpos[parent]),
            "solver_iterations": int(data.solver_niter[0]),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
