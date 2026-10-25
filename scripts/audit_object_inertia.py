"""Audit reconstructed object inertias without changing simulation parameters."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, load_config


def rotation(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quaternion)
    return result.reshape(3, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config()
    print("Building all 237 object variants for inertial audit", flush=True)
    bank = ObjectBank(args.data_root, config)
    rows = []
    for variant in bank.variants:
        mass = float(variant.body["body_mass"])
        inertia = variant.body["body_inertia"]
        com = variant.body["body_ipos"]
        axes = rotation(variant.body["body_iquat"])
        tensor = axes @ np.diag(inertia) @ axes.T
        # E[(x-COM)(x-COM)^T] derived independently from the inertia tensor.
        covariance = (0.5 * np.trace(tensor) * np.eye(3) - tensor) / mass
        lower, upper = variant.vertices.min(0), variant.vertices.max(0)
        variance_upper = (upper - com) * (com - lower)
        maximum_radius2 = ((variant.vertices - com) ** 2).sum(-1).max()
        rows.append({
            "object_id": variant.object_id, "scale": variant.scale,
            "mass_kg": mass, "inertia_principal_kg_m2": inertia.tolist(),
            "inertia_in_object_frame_kg_m2": tensor.tolist(),
            "center_of_mass_m": com.tolist(), "inertial_quaternion":
                variant.body["body_iquat"].tolist(),
            "object_aabb_m": [lower.tolist(), upper.tolist()],
            "radii_of_gyration_m": np.sqrt(inertia / mass).tolist(),
            "covariance_eigenvalues_m2": np.linalg.eigvalsh(covariance).tolist(),
            "checks": {
                "finite_positive_mass_and_inertia": bool(
                    np.isfinite([mass, *inertia]).all() and mass > 0 and (inertia > 0).all()
                ),
                "triangle_inequalities": bool((inertia.sum() - 2 * inertia >= -1e-12).all()),
                "quaternion_unit_norm": bool(np.isclose(
                    np.linalg.norm(variant.body["body_iquat"]), 1, atol=1e-10
                )),
                "center_inside_mesh_aabb": bool(((com >= lower) & (com <= upper)).all()),
                "inertia_within_mass_and_radius_bound": bool(
                    (inertia / mass <= maximum_radius2 + 1e-10).all()
                ),
                "variance_within_coordinate_support_bounds": bool(
                    (np.diag(covariance) <= variance_upper + 1e-10).all()
                ),
            },
        })
    normalized = {}
    for row in rows:
        tensor = np.array(row["inertia_in_object_frame_kg_m2"]) / row["scale"] ** 5
        key = row["object_id"]
        previous = normalized.setdefault(key, tensor)
        row["scale_s5_tensor_relative_error"] = float(
            np.linalg.norm(tensor - previous) / np.linalg.norm(previous)
        )
    names = list(rows[0]["checks"])
    result = {
        "scope": "object physical parameters only; no dynamics or parameter changes",
        "variants": len(rows), "objects": len(normalized),
        "mass_source": "configured common nominal mass, not measured per-object masses",
        "nominal_mass_at_scale1_kg": config["objects"]["nominal_mass"],
        "random_mass_multiplier": config["randomization"]["mass_multiplier"],
        "check_failures": {
            name: sum(not row["checks"][name] for row in rows) for name in names
        },
        "max_scale_s5_tensor_relative_error": max(
            row["scale_s5_tensor_relative_error"] for row in rows
        ),
        "physical_calibration_or_paper_alignment_proven": False,
        "checks_are_necessary_not_sufficient": True,
        "source_sha256": {str(path): sha256(path) for path in (
            Path(__file__), Path("src/boya_blind_grasp/task.py"),
            Path("src/boya_blind_grasp/warp_task.py"), Path("configs/reproduction.toml"),
        )},
        "rows": rows,
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("rows", "source_sha256")}), flush=True)


if __name__ == "__main__":
    main()
