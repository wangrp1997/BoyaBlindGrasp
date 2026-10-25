"""Separate contact generation from Warp dynamics using unchanged recorded assets.

The CPU-contact branch is a diagnostic oracle, not a production backend. It
recomputes CPU contacts at the current Warp pose and transfers only contacts;
the Warp solver, integrator, velocities and warmstart evolve normally.
"""

import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp
from analyze_reset_support import cpu_scene, pose_excursion
from audit_initial_support_poses import stable_faces
from scipy.spatial.transform import Rotation

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.settling import Settling, within_pose_window
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.warp_collision import configure_collision_kernels

CONTACT_FIELDS = (
    "dist", "pos", "frame", "includemargin", "friction", "solref",
    "solreffriction", "solimp", "dim", "geom", "adhesion",
)


def initial_data(model, initial):
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = initial[:7], initial[7:]
    return data


def summarize(states, counts, forces, normals, dt, settings):
    reference = states[0, :7].copy()
    held = 0
    accepted = None
    for frame, state in enumerate(states[1:], 1):
        if within_pose_window(state[:7], reference, settings):
            held += 1
        else:
            held = 0
            reference = state[:7].copy()
        if (held >= int(np.ceil(settings.hold / dt))
                and frame >= int(np.ceil(settings.minimum / dt))):
            accepted = frame * dt
            break
    tail = round(1 / dt)
    return {
        "last_second": pose_excursion(states[-tail - 1:]),
        "full_trajectory": pose_excursion(states),
        "pose_window_first_stable_s": accepted,
        "pose_window_acceptance_s": (
            accepted if accepted is not None and accepted <= settings.maximum else None
        ),
        "no_contact_steps": int((counts == 0).sum()),
        "last_second_no_contact_steps": int((counts[-tail:] == 0).sum()),
        "last_second_mean_support_N": forces[-tail:, :3].mean(axis=0).tolist(),
        "maximum_contact_normal_horizontal": float(normals.max(initial=0)),
    }


def run_cpu(model, initial, steps, quantize=None):
    data = initial_data(model, initial)
    states = np.empty((steps + 1, 13))
    counts = np.empty(steps, dtype=np.int32)
    forces = np.empty((steps, 6))
    normals = np.zeros(steps)
    states[0] = initial
    for step in range(steps):
        mujoco.mj_step(model, data)
        if quantize in ("position", "state"):
            data.qpos[:] = data.qpos.astype(np.float32)
        if quantize in ("velocity", "state"):
            data.qvel[:] = data.qvel.astype(np.float32)
        states[step + 1] = np.r_[data.qpos, data.qvel]
        counts[step] = data.ncon
        forces[step] = data.qfrc_constraint
        if data.ncon:
            normals[step] = np.linalg.norm(data.contact.frame[:, :2], axis=-1).max()
    return states, counts, forces, normals


def contact_buffers(device_data):
    buffers = {}
    for field in CONTACT_FIELDS:
        view = wp.to_torch(getattr(device_data.contact, field))
        buffers[field] = (view, np.zeros(tuple(view.shape), dtype=view.cpu().numpy().dtype))
    return buffers


def transfer_contacts(cpu, device, buffers):
    count = cpu.ncon
    if count > device.naconmax:
        raise RuntimeError("Diagnostic CPU contact transfer overflow")
    for field, (target, values) in buffers.items():
        values.fill(0)
        values[:count] = np.asarray(getattr(cpu.contact, field)).reshape(values[:count].shape)
        target.copy_(torch.as_tensor(values, device=target.device))
    wp.to_torch(device.nacon).fill_(count)
    wp.to_torch(device.contact.worldid).zero_()
    wp.to_torch(device.contact.type).fill_(1)
    wp.to_torch(device.contact.geomcollisionid).zero_()


def run_warp(model, initial, steps, cpu_contacts):
    device_model = mw.put_model(model)
    device_model.opt.run_collision_detection = not cpu_contacts
    data = initial_data(model, initial)
    # Compile on disposable state so the measured trajectory starts untouched.
    warmup = mw.put_data(model, data, nconmax=32, njmax=96)
    mw.step(device_model, warmup)
    wp.synchronize()
    device = mw.put_data(model, initial_data(model, initial), nconmax=32, njmax=96)
    graph = torch.cuda.CUDAGraph()
    previous_stream = wp.get_stream()
    try:
        with torch.cuda.graph(graph):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            wp.set_stream(stream)
            with wp.ScopedCapture(
                stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL
            ):
                mw.step(device_model, device)
    finally:
        wp.set_stream(previous_stream)
    np.testing.assert_array_equal(device.qpos.numpy()[0], initial[:7].astype(np.float32))
    qpos, qvel = wp.to_torch(device.qpos), wp.to_torch(device.qvel)
    states = torch.empty((steps + 1, 13), device="cuda:0")
    counts = torch.empty(steps, dtype=torch.int32, device="cuda:0")
    forces = torch.empty((steps, 6), device="cuda:0")
    normals = torch.zeros(steps, device="cuda:0")
    states[0] = torch.as_tensor(initial, device="cuda:0", dtype=states.dtype)
    cpu = mujoco.MjData(model) if cpu_contacts else None
    buffers = contact_buffers(device) if cpu_contacts else None
    ids = torch.arange(device.naconmax, device="cuda:0")
    for step in range(steps):
        if cpu_contacts:
            cpu.qpos[:] = qpos[0].cpu().numpy()
            mujoco.mj_fwdPosition(model, cpu)
            transfer_contacts(cpu, device, buffers)
        graph.replay()
        states[step + 1, :7], states[step + 1, 7:] = qpos[0], qvel[0]
        counts[step] = wp.to_torch(device.nacon)[0]
        forces[step] = wp.to_torch(device.qfrc_constraint)[0]
        horizontal = wp.to_torch(device.contact.frame)[:, 0, :2].norm(dim=-1)
        normals[step] = torch.where(ids < counts[step], horizontal, 0).max()
    wp.synchronize()
    if device.overflow.numpy().any():
        raise RuntimeError("Warp diagnostic capacity overflow")
    return tuple(value.cpu().numpy() for value in (states, counts, forces, normals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=Path("runs/remaining_reset_trace_support_4096_20261024"))
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    parser.add_argument("--worlds", nargs="+", type=int, default=[863, 595, 3177])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--initial-pose", choices=[
        "recorded", "closest_stable_face", "widest_stable_face"],
                        default="recorded", help="Diagnostic geometric pose override")
    parser.add_argument("--modes", nargs="+", choices=[
        "cpu", "warp", "warp_cpu_contacts", "cpu_float32_position",
        "cpu_float32_velocity", "cpu_float32_state"],
                        default=["cpu", "warp", "warp_cpu_contacts"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    torch.set_num_threads(2)
    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    wp.init()
    wp.set_device("cuda:0")
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    configure_collision_kernels("support_v1")
    config_path = args.run / "configuration.json"
    config = json.loads(config_path.read_text())
    bank = ObjectBank(args.data_root, config)
    initial = np.load(args.run / "initial_world_state.npz")
    choices = np.load(args.run / "variant_index.npy")
    trace = np.load(args.run / "object_motion_1ms.npy", mmap_mode="r")
    manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    meshes = {row["id"]: args.data_root / "ycb" / row["mesh"]
              for row in manifest["objects"] if row.get("mesh")}
    settings = Settling.from_task(dict(config["task"], settle_mode="pose_window_v1",
                                     settle_pose_window_seconds=2.,
                                     settle_position_tolerance=.0005,
                                     settle_rotation_tolerance=float(np.deg2rad(.5))))
    report = {
        "scope": __doc__, "settings": dataclasses.asdict(settings), "results": [],
        "source_run": str(args.run), "source_report_sha256": sha256(args.run / "report.json"),
        "configuration_sha256": sha256(config_path), "script_sha256": sha256(__file__),
        "mujoco_version": mujoco.__version__,
        "limitations": ["Isolated object and unchanged finite box table; no robot.",
                        "CPU contacts are recomputed at each current Warp pose, not replayed.",
                        "No production model, guard, assets or installed packages changed.",
                        "Warmstart evolves naturally; no source solver snapshot is restored.",
                        "Optional CPU quantization branches are diagnostics, not model fixes."],
    }
    for world in args.worlds:
        variant = bank.variants[int(choices[world])]
        model = cpu_scene(bank, variant, float(initial["mass_multiplier"][world]),
                          meshes[variant.object_id])
        state = np.asarray(trace[0, world], dtype=np.float64)
        state = state.copy()
        pose_override_angle = 0.
        if args.initial_pose != "recorded":
            normals, support = stable_faces(bank, variant)
            rotation = Rotation.from_quat(state[[4, 5, 6, 3]])
            world_normals = rotation.apply(normals)
            score = (support["stable_face_margin_ratios"]
                     if args.initial_pose == "widest_stable_face" else -world_normals[:, 2])
            selected = world_normals[np.argmax(score)]
            correction, _ = Rotation.align_vectors([[0, 0, -1]], [selected])
            pose_override_angle = float(np.rad2deg(correction.magnitude()))
            rotation = correction * rotation
            state[3:7] = rotation.as_quat()[[3, 0, 1, 2]]
            geom = model.geom("object_geom").id
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local_rotation = Rotation.from_quat(model.geom_quat[geom][[1, 2, 3, 0]])
            vertices = (local_rotation.apply(model.mesh_vert[start:start + count])
                        + model.geom_pos[geom])
            table = model.geom("table").id
            top = model.geom_pos[table, 2] + model.geom_size[table, 2]
            state[2] = top - rotation.apply(vertices)[:, 2].min()
        mujoco.mj_saveLastXML(str(args.output / f"world{world}.xml"), model)
        for mode in args.modes:
            started = time.monotonic()
            quantize = (
                mode.removeprefix("cpu_float32_") if mode.startswith("cpu_float32_") else None
            )
            arrays = (run_cpu(model, state, args.steps, quantize) if mode.startswith("cpu") else
                      run_warp(model, state, args.steps, mode == "warp_cpu_contacts"))
            np.savez_compressed(args.output / f"world{world}_{mode}.npz", states=arrays[0],
                                contacts=arrays[1], forces=arrays[2], normals=arrays[3])
            row = {"world": world, "object_id": variant.object_id, "scale": variant.scale,
                   "mode": mode, "steps": args.steps, "physics_dt": model.opt.timestep,
                   "initial_pose_mode": args.initial_pose,
                   "initial_pose_correction_deg": pose_override_angle,
                   "initial_state": state.tolist(),
                   "mass_kg": float(model.body_mass[1]),
                   "wall_seconds": time.monotonic() - started,
                   **summarize(*arrays, model.opt.timestep, settings)}
            report["results"].append(row)
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
