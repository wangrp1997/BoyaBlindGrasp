"""Audit explicit human/Boya landmarks and a small, fixed-scale root contrast.

The human labels and all robot geometry are real inputs. Correspondence names
are not a claim of anatomical calibration. No robot asset, runtime controller,
default normalization or PCA artifact is changed by this diagnostic.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.landmarks import HUMAN_NAMES, PALM_ANCHORS, rigid_alignment
from boya_blind_grasp.mesh_audit import TriangleSurfaceAudit
from boya_blind_grasp.prior import DEXYCB_FINGERS
from boya_blind_grasp.retargeting import (
    FIT_INDICES,
    LINK_NAMES,
    TIP_INDICES,
    BoyaHandGeometry,
    DexBoyaRetargeter,
    derive_hand_urdf,
)
from boya_blind_grasp.robot import FINGER_JOINTS, repository_root

CONDITIONS = ("fixed_wrist", "mcp_translation", "mcp_rigid", "free_root")


def structure_audit(geometry):
    source = repository_root() / "assets/sources/ur16e_boya.urdf"
    source_joints = {j.get("name"): j for j in ET.parse(source).getroot().findall("joint")}
    geometry.forward(geometry.neutral)
    palm = geometry.data.xpos[geometry.body_ids[0]].copy()
    rotation = geometry.data.xmat[geometry.body_ids[0]].reshape(3, 3).copy()
    bodies = ["palm"] + [
        finger + part
        for finger in DEXYCB_FINGERS
        for part in ("base", "proximal", "middle", "distal", "tip")
    ]
    points = {
        name: ((geometry.data.xpos[geometry.model.body(name).id] - palm) @ rotation).tolist()
        for name in bodies
    }
    joints = []
    for name in FINGER_JOINTS:
        source_joint = source_joints[name]
        joint = geometry.model.joint(name).id
        joints.append(
            {
                "name": name,
                "parent": source_joint.find("parent").get("link"),
                "child": source_joint.find("child").get("link"),
                "source_origin_xyz_m": source_joint.find("origin").get("xyz"),
                "source_origin_rpy_rad": source_joint.find("origin").get("rpy"),
                "source_axis": source_joint.find("axis").get("xyz"),
                "limits_rad": geometry.model.jnt_range[joint].tolist(),
                "palm_anchor_m": ((geometry.data.xanchor[joint] - palm) @ rotation).tolist(),
                "palm_axis": (geometry.data.xaxis[joint] @ rotation).tolist(),
            }
        )
    sweeps = {}
    for finger, index in zip(DEXYCB_FINGERS, (1, 5, 9, 13, 17), strict=True):
        name = finger.upper() + "J4"
        j = FINGER_JOINTS.index(name)
        angles = np.linspace(*geometry.limits[j], 25)
        points_on_arc = []
        for angle in angles:
            posture = geometry.neutral.copy()
            posture[j] = angle
            points_on_arc.append(geometry.forward(posture)[index].copy())
        points_on_arc = np.array(points_on_arc)
        sweeps[finger] = {
            "joint": name,
            "landmark": LINK_NAMES[index],
            "base_to_proximal_m": float(
                np.linalg.norm(np.array(points[finger + "proximal"]) - points[finger + "base"])
            ),
            "endpoint_span_m": float(np.linalg.norm(points_on_arc[-1] - points_on_arc[0])),
            "angles_rad": angles.tolist(),
            "points_palm_m": points_on_arc.tolist(),
            "other_fingers_and_axes": "zero; not a measured hardware trajectory",
        }
    geometry.forward(geometry.neutral)
    return {
        "points_palm_m": points,
        "active_joints": joints,
        "base_axis_sweeps": sweeps,
        "mapping": [
            {
                "index": i,
                "human_toolkit_name": HUMAN_NAMES[i],
                "robot_body_origin": name,
                "used_in_position_loss": bool(i in FIT_INDICES),
                "anatomically_calibrated": False,
            }
            for i, name in enumerate(LINK_NAMES)
        ],
        "omitted_base_nodes": [f + "base" for f in DEXYCB_FINGERS],
        "thumb_note": "Use literal DexYCB mcp/pip/dip names; CMC/MCP/IP equivalence unproven",
    }


def metrics(geometry, posture, local_human):
    points = geometry.forward(posture)
    robot_width = np.linalg.norm(geometry.neutral_points[17] - geometry.neutral_points[5])
    human_width = np.linalg.norm(local_human[17] - local_human[5])
    gaps = np.linalg.norm(points[TIP_INDICES[1:]] - points[4], axis=1) / robot_width
    source_gaps = (
        np.linalg.norm(local_human[TIP_INDICES[1:]] - local_human[4], axis=1) / human_width
    )
    directions = []
    for indices in DEXYCB_FINGERS.values():
        a, b = [np.diff(v[list(indices)], axis=0) for v in (points, local_human)]
        directions.extend(
            np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        )
    penetration, pair = geometry.self_penetration()
    return {
        "fit_point_rmse_m": float(
            np.sqrt(np.mean(np.sum((points[FIT_INDICES] - local_human[FIT_INDICES]) ** 2, axis=1)))
        ),
        "source_aperture_mae": float(np.mean(np.abs(gaps - source_gaps))),
        "source_aperture_bias": float(np.mean(gaps - source_gaps)),
        "source_bone_angle_deg": float(np.rad2deg(np.arccos(np.clip(directions, -1, 1))).mean()),
        "mcp_rmse_m": float(
            np.sqrt(
                np.mean(np.sum((points[PALM_ANCHORS] - local_human[PALM_ANCHORS]) ** 2, axis=1))
            )
        ),
        "mean_flexion_rad": float(np.mean(posture[[2, 3, 5, 6, 8, 9, 11, 12, 14, 15]])),
        "self_penetration_m": penetration,
        "pair": pair,
    }


def summarize(rows):
    good = [row for row in rows if row.get("converged")]
    result = {
        "frames": len(rows),
        "converged": len(good),
        "budget_exhausted": sum(row.get("budget_exhausted", False) for row in rows),
        "failures": sum(row.get("failure") is not None for row in rows),
        "over_2mm": sum(row["self_penetration_m"] > 0.002 for row in good),
    }
    for key in (
        "fit_point_rmse_m",
        "source_aperture_mae",
        "source_aperture_bias",
        "source_bone_angle_deg",
        "mcp_rmse_m",
        "mean_flexion_rad",
        "self_penetration_m",
        "root_translation_m",
        "root_rotation_deg",
    ):
        values = [row[key] for row in good]
        result[key] = (
            {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(np.max(values)),
            }
            if values
            else None
        )
    result["triangle_checks"] = sum(row.get("triangle_check") is not None for row in good)
    result["triangle_intersections"] = sum(
        row["triangle_check"]["triangle_surface_intersection"]
        for row in good
        if row.get("triangle_check") is not None
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/comparison.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = np.load(args.input, allow_pickle=False)
    records = json.loads(str(source["records"]))
    clips = sorted({r["clip"] for r in records if r["split"] in ("fit", "validation")})
    selected = []
    for clip in clips:
        indices = [i for i, row in enumerate(records) if row["clip"] == clip]
        selected.extend(indices[i] for i in np.linspace(0, len(indices) - 1, 5, dtype=int))
    selected = np.array(selected)
    geometry = BoyaHandGeometry()
    structure = structure_audit(geometry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    urdf = args.output.parent / "landmark_audit_hand.urdf"
    provenance = derive_hand_urdf(urdf)
    fixed = DexBoyaRetargeter("position", urdf, function_tolerance=1e-12)
    free = DexBoyaRetargeter("position", urdf, free_root=True, function_tolerance=1e-12)
    checker = TriangleSurfaceAudit(geometry.model, geometry.data)
    saved_postures = np.full((len(CONDITIONS), len(selected), 16), np.nan)
    saved_targets = np.full((len(CONDITIONS), len(selected), 21, 3), np.nan)
    root_transforms = np.full((len(CONDITIONS), len(selected), 4, 4), np.nan)
    rows, variants = {}, {}
    for number, condition in enumerate(CONDITIONS):
        adapter = free if condition == "free_root" else fixed
        values, last_clip = [], None
        for offset, index in enumerate(selected):
            record = records[index]
            if record["clip"] != last_clip:
                adapter.reset()
                last_clip = record["clip"]
            raw = geometry.targets(source["human"][index], normalization="uniform", scale=1.0)
            rotation, translation = np.eye(3), np.zeros(3)
            if condition == "mcp_translation":
                translation = geometry.neutral_points[PALM_ANCHORS].mean(axis=0) - raw[
                    PALM_ANCHORS
                ].mean(axis=0)
            elif condition == "mcp_rigid":
                rotation, translation = rigid_alignment(
                    raw[PALM_ANCHORS], geometry.neutral_points[PALM_ANCHORS]
                )
            target = raw @ rotation.T + translation
            row = {**record, "original_index": int(index), "failure": None}
            try:
                posture, status = adapter.solve(target)
                transform = np.eye(4)
                if condition == "free_root":
                    transform = adapter.palm_transform(root=status["root_parameters"])
                    local_human = (raw - transform[:3, 3]) @ transform[:3, :3]
                else:
                    transform[:3, :3] = rotation.T
                    transform[:3, 3] = -rotation.T @ translation
                    local_human = target
                row.update(status)
                row.update(metrics(geometry, posture, local_human))
                row["root_translation_m"] = float(np.linalg.norm(transform[:3, 3]))
                row["root_rotation_deg"] = float(
                    np.rad2deg(np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1)))
                )
                row["triangle_check"] = checker.worst_hand_pair(set(geometry.index.contact_bodies))
                saved_postures[number, offset] = posture
                saved_targets[number, offset] = local_human
                root_transforms[number, offset] = transform
            except (ValueError, RuntimeError) as exc:
                row["failure"] = str(exc)
                adapter.reset()
            values.append(row)
        rows[condition] = values
        variants[condition] = {
            "by_split": {
                split: summarize([row for row in values if row["split"] == split])
                for split in ("fit", "validation")
            }
        }
        print(
            condition,
            {
                s: {k: v[k] for k in ("frames", "converged", "over_2mm", "budget_exhausted")}
                for s, v in variants[condition]["by_split"].items()
            },
            flush=True,
        )
    result = {
        "kind": "human/Boya landmark structure and root alignment diagnosis",
        "date": "2026-10-22",
        "protocol": {
            "mode": "Position",
            "scale": 1.0,
            "frames_per_clip": 5,
            "fit_frames": sum(records[i]["split"] == "fit" for i in selected),
            "validation_frames": sum(records[i]["split"] == "validation" for i in selected),
            "test_subject_10_used": False,
            "conditions": CONDITIONS,
            "same_source_geometry": True,
            "palm_anchors": PALM_ANCHORS.tolist(),
            "fit_landmarks": FIT_INDICES.tolist(),
            "optimizer": {
                "ftol_abs": 1e-12,
                "ftol_rel": 1e-8,
                "xtol_rel": 1e-6,
                "max_evaluations": 300,
                "normal_delta": 0.0,
                "same_settings_for_all_conditions": True,
                "note": "Tighter than historical audit; default adapter tolerance unchanged",
            },
            "bone_replacement": False,
            "individual_mcp_anchoring": False,
            "root_optimization_note": (
                "free root uses the same objective but a larger feasible space; "
                "lower fit error alone is not evidence of better anatomy"
            ),
            "convergence_summary_excludes_budget_candidates": True,
            "physical_rollout": False,
            "runtime_robot_modified": False,
            "default_changed": False,
            "prior_exported": False,
        },
        "structure": structure,
        "derived_urdf": provenance,
        "input_sha256": sha256(args.input),
        "source_sha256": {
            str(p.relative_to(repository_root())): sha256(p)
            for p in (
                Path(__file__).resolve(),
                repository_root() / "src/boya_blind_grasp/landmarks.py",
                repository_root() / "src/boya_blind_grasp/retargeting.py",
            )
        },
        "variants": variants,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        postures=saved_postures,
        targets=saved_targets,
        root_transforms=root_transforms,
        original_indices=selected,
        conditions=np.array(CONDITIONS),
    )


if __name__ == "__main__":
    main()
