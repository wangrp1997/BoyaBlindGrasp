"""Record actual object motion during full-YCB reset, without a policy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.settling import ResetNotSettledError
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


@wp.kernel
def record_contacts(
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i),
    geom_body: wp.array(dtype=int),
    object_geom: int,
    table_geom: int,
    frame: int,
    output: wp.array3d(dtype=int),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] > 0.0:
        return
    ga, gb = geoms[contact][0], geoms[contact][1]
    if ga < 0 or gb < 0 or (ga != object_geom and gb != object_geom):
        return
    other = gb if ga == object_geom else ga
    slot = int(2)
    if other == table_geom:
        slot = 0
    elif geom_body[other] != 0:
        slot = 1
    wp.atomic_add(output, frame, world[contact], slot, 1)


def percentiles(value):
    return {str(p): float(np.percentile(value, p)) for p in (0, 25, 50, 75, 95, 100)}


def window_metrics(motion, duration, dt):
    length = min(len(motion), round(duration / dt) + 1)
    selected = motion[-length:]
    position, quaternion = selected[..., :3], selected[..., 3:7]
    delta = position - position[0]
    quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    signs = torch.where((quaternion * quaternion[0]).sum(-1, keepdim=True) >= 0, 1, -1)
    chord = torch.linalg.vector_norm(quaternion * signs - quaternion[0], dim=-1)
    angle = 4 * torch.asin((chord / 2).clamp(0, 1))
    values = {
        "max_position_excursion_m": torch.linalg.vector_norm(delta, dim=-1).amax(0),
        "max_horizontal_excursion_m": torch.linalg.vector_norm(delta[..., :2], dim=-1).amax(0),
        "max_vertical_excursion_m": delta[..., 2].abs().amax(0),
        "net_position_drift_m": torch.linalg.vector_norm(delta[-1], dim=-1),
        "position_path_length_m": torch.linalg.vector_norm(
            position[1:] - position[:-1], dim=-1
        ).sum(0),
        "max_rotation_excursion_deg": angle.amax(0) * (180 / np.pi),
    }
    arrays = {key: value.cpu().numpy() for key, value in values.items()}
    position_mm = arrays["max_position_excursion_m"] * 1000
    rotation = arrays["max_rotation_excursion_deg"]
    summary = {
        "duration_seconds": (length - 1) * dt,
        "percentiles": {key: percentiles(value) for key, value in arrays.items()},
        "descriptive_counts_not_acceptance_thresholds": [
            {"position_mm": threshold, "rotation_deg": threshold,
             "within_both": int(((position_mm <= threshold) & (rotation <= threshold)).sum())}
            for threshold in (0.1, 0.5, 1, 2, 5)
        ],
    }
    return arrays, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warp-collision-kernel", choices=("legacy", "support_v1"))
    parser.add_argument("--settle-max-seconds", type=float,
                        help="Diagnostic wait limit override; production defaults stay unchanged")
    parser.add_argument("--support-pose-initialization", action="store_true",
                        help="Diagnostic: start each hull on its widest stable support triangle")
    parser.add_argument("--support-pose-catalog", type=Path,
                        help="Diagnostic: use verified per-variant poses with randomized yaw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.support_pose_initialization and args.support_pose_catalog:
        parser.error("Use one diagnostic pose preparation at a time")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config = load_config(args.config)
    if args.warp_collision_kernel is not None:
        config["simulation"]["warp_collision_kernel"] = args.warp_collision_kernel
    if args.settle_max_seconds is not None:
        config["task"]["settle_max_seconds"] = args.settle_max_seconds
    if args.support_pose_initialization:
        config["diagnostic_support_pose_initialization"] = "widest_stable_face"
    if args.support_pose_catalog:
        config["diagnostic_support_pose_initialization"] = "verified_support_pose_v1"
        config["diagnostic_support_pose_catalog"] = {
            "path": str(args.support_pose_catalog.resolve()),
            "sha256": sha256(args.support_pose_catalog),
        }
    config["prior"]["path"] = str(args.prior.resolve())
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    print("Building full object bank", flush=True)
    bank = ObjectBank(args.data_root, config)
    env = WarpTask(bank, worlds=args.worlds, seed=args.seed)
    dt = config["task"]["physics_dt"]
    maximum = round(config["task"]["settle_max_seconds"] / dt)
    motion = torch.empty((maximum + 1, args.worlds, 13), device=env.device)
    constraint = torch.empty((maximum, args.worlds, 6), device=env.device)
    contacts = wp.zeros((maximum, args.worlds, 3), dtype=int, device=env.physics.device)
    address, dof = env.index.object_qpos, env.index.object_dof
    object_geom = env.reference.model.geom("object_geom").id
    table_geom = env.reference.model.geom("table").id
    object_constraint = wp.to_torch(env.physics.data.qfrc_constraint)[:, dof:dof + 6]
    original = env.physics.step
    steps = 0
    initial_state = {}
    support_pose_audit = []

    def prepare_support_poses():
        from audit_initial_support_poses import stable_faces
        from scipy.spatial.transform import Rotation

        qpos = env.qpos.cpu().numpy().copy()
        choices = env.variant_index.cpu().numpy()
        cache = {}
        catalog = {}
        if args.support_pose_catalog:
            data = json.loads(args.support_pose_catalog.read_text())
            catalog = {(row["object_id"], row["scale"]): row for row in data["entries"]}
        table = env.reference.model.geom("table").id
        table_top = (env.reference.model.geom_pos[table, 2]
                     + env.reference.model.geom_size[table, 2])
        for world, choice in enumerate(choices):
            choice = int(choice)
            variant = bank.variants[choice]
            if choice not in cache:
                if not catalog:
                    normals, summary = stable_faces(bank, variant)
                    selected = int(np.argmax(summary["stable_face_margin_ratios"]))
                start = bank.model.mesh_vertadr[variant.mesh_id]
                count = bank.model.mesh_vertnum[variant.mesh_id]
                local_rotation = Rotation.from_quat(variant.geom["geom_quat"][[1, 2, 3, 0]])
                vertices = (local_rotation.apply(bank.model.mesh_vert[start:start + count])
                            + variant.geom["geom_pos"])
                cache[choice] = (None if catalog else normals[selected], vertices)
            normal, vertices = cache[choice]
            old = Rotation.from_quat(qpos[world, address + np.array([4, 5, 6, 3])])
            if catalog:
                pose = catalog[(variant.object_id, variant.scale)]["pose_wxyz"]
                template = Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]])
                old_matrix = old.as_matrix()
                yaw = np.arctan2(old_matrix[1, 0], old_matrix[0, 0])
                rotation = Rotation.from_euler("z", yaw) * template
                correction = rotation * old.inv()
            else:
                correction, _ = Rotation.align_vectors([[0, 0, -1]], [old.apply(normal)])
                rotation = correction * old
            qpos[world, address + 3:address + 7] = rotation.as_quat()[[3, 0, 1, 2]]
            qpos[world, address + 2] = table_top - rotation.apply(vertices)[:, 2].min()
            support_pose_audit.append({"world": world, "object_id": variant.object_id,
                                       "scale": variant.scale,
                                       "correction_deg": float(np.rad2deg(correction.magnitude()))})
        env.qpos.copy_(env.tensor(qpos))
        env.physics.mw.forward(env.physics.model, env.physics.data)

    def capture():
        nonlocal steps
        if steps == 0:
            if args.support_pose_initialization or args.support_pose_catalog:
                prepare_support_poses()
            for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
                initial_state[name] = wp.to_torch(getattr(env.physics.data, name)).clone()
            motion[0, :, :7].copy_(env.qpos[:, address:address + 7])
            motion[0, :, 7:].copy_(env.qvel[:, dof:dof + 6])
            assert bool((motion[0, :, 7:] == 0).all())
        original()
        steps += 1
        motion[steps, :, :7].copy_(env.qpos[:, address:address + 7])
        motion[steps, :, 7:].copy_(env.qvel[:, dof:dof + 6])
        constraint[steps - 1].copy_(object_constraint)
        data = env.physics.data
        wp.launch(
            record_contacts, dim=data.contact.dist.shape[0], device=env.physics.device,
            inputs=[data.nacon, data.contact.worldid, data.contact.dist, data.contact.geom,
                    env.physics.model.geom_bodyid, object_geom, table_geom, steps - 1, contacts],
        )
        if steps % 1000 == 0:
            print(f"Recorded {steps * dt:.1f} seconds of reset dynamics", flush=True)

    env.physics.step = capture
    failures = []
    try:
        env.reset()
    except ResetNotSettledError as error:
        failures = error.failures
    finally:
        env.physics.step = original
    env._check_state_and_capacity()
    motion = motion[:steps + 1]
    assert bool(torch.isfinite(motion).all())
    choices = env.variant_index.cpu().numpy()
    failed_mask = np.zeros(args.worlds, dtype=bool)
    failed_mask[[item["world"] for item in failures]] = True
    contact_array = wp.to_torch(contacts)[:steps].cpu().numpy()
    report = {
        "scope": "actual reset preparation trajectory; no actor, approach or policy steps",
        "diagnostic_support_pose_initialization": bool(args.support_pose_initialization),
        "diagnostic_support_pose_catalog": config.get("diagnostic_support_pose_catalog"),
        "worlds": args.worlds, "seed": args.seed, "physics_dt": dt, "steps": steps,
        "warp_collision_kernel": config["simulation"].get("warp_collision_kernel", "legacy"),
        "reset_acceptance_mode": config["task"].get("settle_mode", "fixed"),
        "spawn_orientation": config["task"].get("spawn_orientation", "mesh_frame"),
        "reset_acceptance_settings": {
            key: value for key, value in config["task"].items() if key.startswith("settle_")
        },
        "initial_applied_force_max_abs": {
            name: float(initial_state[name].abs().max())
            for name in ("qfrc_applied", "xfrc_applied")
        },
        "represented_variants": len(np.unique(choices)),
        "strict_gate_failed": len(failures), "strict_gate_passed": args.worlds - len(failures),
        "strict_gate_failures": failures,
        "contacts_sampled_every_seconds": dt,
        "worlds_with_sampled_robot_object_contact": int((contact_array[..., 1] > 0).any(0).sum()),
        "worlds_with_sampled_other_world_object_contact": int(
            (contact_array[..., 2] > 0).any(0).sum()
        ),
        "prior_sha256": sha256(args.prior), "original_paper_environment": False,
        "windows": {}, "per_world": [],
    }
    for duration in (0.2, 1.0, 4.0):
        arrays, summary = window_metrics(motion, duration, dt)
        position_mm = arrays["max_position_excursion_m"] * 1000
        rotation = arrays["max_rotation_excursion_deg"]
        summary["strict_failures_within_1mm_and_1deg"] = int(
            (failed_mask & (position_mm <= 1) & (rotation <= 1)).sum()
        )
        report["windows"][str(duration)] = summary
        if duration == 1.0:
            for world, choice in enumerate(choices):
                variant = bank.variants[int(choice)]
                report["per_world"].append({
                    "world": world, "object_id": variant.object_id, "scale": variant.scale,
                    "strict_gate_failed": bool(failed_mask[world]),
                    **{key: float(value[world]) for key, value in arrays.items()},
                })
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("strict_gate_failures", "per_world")}), flush=True)
    np.save(args.output / "object_motion_1ms.npy", motion.cpu().numpy())
    np.save(args.output / "object_generalized_constraint.npy", constraint[:steps].cpu().numpy())
    np.save(args.output / "contact_counts_1ms.npy", contact_array)
    np.save(args.output / "variant_index.npy", choices)
    np.savez_compressed(
        args.output / "initial_world_state.npz",
        **{name: value.cpu().numpy() for name, value in initial_state.items()},
        **{name: getattr(env, name).cpu().numpy()
           for name in (
               "mass_multiplier", "gain_multiplier", "speed_multiplier", "settling_steps")},
    )
    report["source_sha256"] = {
        str(path.relative_to(repository_root())): sha256(path)
        for path in [Path(__file__), repository_root() / "configs/reproduction.toml",
                     *sorted((repository_root() / "src/boya_blind_grasp").glob("*.py"))]
    }
    report["wall_seconds_including_allocation"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if support_pose_audit:
        (args.output / "support_pose_audit.json").write_text(
            json.dumps(support_pose_audit, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
