"""Replay measured 1 ms controls/loads from contact_onset captures on native CPU.

Includes read-only same-state CPU contact analysis and explicitly labelled
diagnostic actuator interventions. These interventions are not training fixes.
External velocity kicks are reapplied from consecutive measured GPU states;
the CPU integration state is otherwise never overwritten during a replay.
"""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def restore_model(env, initial, selection):
    model = env.model
    for key in initial.files:
        if key.startswith("model."):
            destination = getattr(model, key.split(".", 1)[1])
            destination[:] = initial[key][selection].reshape(destination.shape)
    slots = list(env.bank.proxies.geoms)
    active = model.geom_dataid[slots] >= 0
    model.geom_contype[slots] = active.astype(np.int32)
    model.geom_conaffinity[slots] = active.astype(np.int32) * 3
    model.geom_dataid[slots] = np.where(active, model.geom_dataid[slots],
                                       model.geom_dataid[slots[0]])
    model.geom_sameframe[:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    mujoco.mj_setConst(model, env.data)


def deepest(env):
    contacts = []
    for i, c in enumerate(env.data.contact):
        bodies = set(map(int, env.model.geom_bodyid[c.geom]))
        if env.index.object_body in bodies and bodies & set(env.index.contact_bodies):
            contacts.append((c.dist, i))
    if not contacts:
        return np.zeros(5), None
    distance, i = min(contacts)
    c = env.data.contact[i]
    force = np.zeros(6)
    mujoco.mj_contactForce(env.model, env.data, i, force)
    address = c.efc_address
    return np.array([-distance * 1000, force[0], env.data.efc_vel[address],
                     env.data.efc_aref[address], env.data.efc_R[address]]), i


def save_peak(env, output, source, initial, selection, event):
    output.mkdir(parents=True, exist_ok=False)
    arrays = {key: initial[key][selection:selection + 1] for key in initial.files
              if key.startswith("model.")}
    arrays["model.geom_solref"] = env.model.geom_solref[None].copy()
    for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "geom_xpos",
                 "geom_xmat", "xpos", "xmat", "qacc_warmstart"):
        value = np.asarray(getattr(env.data, name))
        if name in ("geom_xmat", "xmat"):
            value = value.reshape(-1, 3, 3)
        arrays["data." + name] = value[None].copy()
    count = env.data.ncon
    arrays["data.nacon"] = np.array([count])
    arrays["data.contact.worldid"] = np.zeros(count, dtype=np.int32)
    for name in ("geom", "dist", "pos", "frame"):
        value = np.asarray(getattr(env.data.contact, name))
        if name == "frame":
            value = value.reshape(-1, 3, 3)
        arrays["data.contact." + name] = value.copy()
    np.savez_compressed(output / "surface_peak_snapshot.npz", **arrays)
    (output / "surface_peak_event.json").write_text(json.dumps(event, indent=2) + "\n")
    for name in ("configuration.json", "protocol.json", "assets.json"):
        shutil.copy2(source / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--world", type=int, default=557)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precontact-ms", type=int, default=200)
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    parser.add_argument("--step-divisor", type=int, choices=(1, 2), default=1,
                        help="CPU diagnostic: hold each recorded 1 ms input over two half steps")
    parser.add_argument("--physical-only", action="store_true",
                        help="Skip same-state and actuator-removal diagnostic branches")
    parser.add_argument("--end-after-peak-ms", type=int,
                        help="Bound the replay window after the largest recorded GPU contact")
    parser.add_argument("--resolved-normal", action="store_true",
                        help="Compare a timestep-resolved discrete contact law; diagnostic only")
    args = parser.parse_args()
    if args.step_divisor != 1 and (args.backend != "cpu" or not args.resolved_normal):
        parser.error("Half steps require CPU and --resolved-normal")
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    selection = protocol["selected_worlds"].index(args.world)
    chunks = []
    for path in sorted(args.capture.glob("step_*.npz")):
        with np.load(path) as saved:
            chunks.append({k: saved[k][:, selection].copy() for k in saved.files if k != "action"})
    trace = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    if args.end_after_peak_ms is not None:
        if args.end_after_peak_ms < 0:
            parser.error("Nonnegative post-peak window required")
        stop = int(trace["GPU_depths_m"][:, 0].argmax()) + args.end_after_peak_ms + 1
        trace = {key: value[:stop] for key, value in trace.items()}
    kicks = np.zeros_like(trace["qvel_before"])
    kicks[1:] = trace["qvel_before"][1:] - trace["qvel_after"][:-1]
    if args.step_divisor == 2:
        trace = {key: np.repeat(value, 2, axis=0) for key, value in trace.items()}
        refined_kicks = np.zeros_like(trace["qvel_before"])
        refined_kicks[::2] = kicks
        kicks = refined_kicks
    depths = trace["GPU_depths_m"][:, 0]
    crossed = np.flatnonzero(depths > 0.001)
    if not len(crossed):
        raise ValueError("Selected world has no GPU hand/object contact deeper than 1 mm")
    start = max(0, int(crossed[0]) - args.precontact_ms * args.step_divisor)
    bank = ObjectBank(protocol["data_root"], config)
    env = PaperTaskEnv(bank, evaluation=True)
    model, data = env.model, env.data
    initial = np.load(args.capture / "initial_states.npz")
    restore_model(env, initial, selection)
    model.opt.timestep /= args.step_divisor
    variant = protocol["variants"][selection]
    object_entry = bank.metadata["objects"][variant]
    original_gain, original_bias = model.actuator_gainprm.copy(), model.actuator_biasprm.copy()
    original_solref = model.geom_solref.copy()
    fingers = env.index.finger_act
    finger_dofs = model.jnt_dofadr[model.actuator_trnid[fingers, 0]]
    results = {}
    modes = ["same_state", "recorded", "hold_finger_commands", "no_finger_drive"]
    if args.backend == "warp" or args.physical_only:
        modes = ["recorded"]
    if args.resolved_normal:
        modes.append("resolved_normal")
    if args.step_divisor == 2:
        modes = ["resolved_normal"]
    for mode in modes:
        model.actuator_gainprm[:], model.actuator_biasprm[:] = original_gain, original_bias
        model.geom_solref[:] = original_solref
        if mode == "resolved_normal":
            # MuJoCo discrete refsafe resolves contact rows at timeconst*ratio=h.
            # Keep the reference impedance, damping ratio, dt and all drives.
            collision = (model.geom_contype | model.geom_conaffinity) != 0
            model.geom_solref[collision, 0] = model.opt.timestep
        if mode == "no_finger_drive":
            model.actuator_gainprm[fingers] = 0
            model.actuator_biasprm[fingers] = 0
        mujoco.mj_resetData(model, data)
        data.qpos[:] = trace["qpos_before"][start]
        data.qvel[:] = trace["qvel_before"][start]
        physics = None
        if args.backend == "warp":
            import torch
            import warp as wp

            from boya_blind_grasp.warp_backend import WarpPhysics

            torch.set_num_threads(2)
            mujoco.mj_forward(model, data)
            physics = WarpPhysics(model, data, worlds=1, constraints_per_world=2048,
                                  collision_kernel=config["simulation"]["warp_collision_kernel"])
        rows, qpos, qvel, actuator, constraint, error = [], [], [], [], [], []
        gpu_depths = []
        maximum = 0.0
        for t in range(start, len(depths)):
            if mode == "same_state":
                data.qpos[:] = trace["qpos_before"][t]
                data.qvel[:] = trace["qvel_before"][t]
            elif physics is not None:
                velocity = wp.to_torch(physics.data.qvel)[0]
                if t > start:
                    velocity.add_(torch.as_tensor(
                        kicks[t],
                        device="cuda:0", dtype=velocity.dtype))
                data.qpos[:] = wp.to_torch(physics.data.qpos)[0].cpu().numpy()
                data.qvel[:] = velocity.cpu().numpy()
            elif t > start:
                data.qvel[:] += kicks[t]
            data.ctrl[:] = trace["ctrl_before"][t]
            data.qfrc_applied[:] = trace["qfrc_applied_before"][t]
            data.xfrc_applied[:] = trace["xfrc_applied_before"][t]
            if mode == "hold_finger_commands":
                data.ctrl[fingers] = trace["ctrl_before"][start, fingers]
            if mode == "no_finger_drive":
                data.qfrc_applied[finger_dofs] = 0
            mujoco.mj_forward(model, data)
            row, contact = deepest(env)
            rows.append(row)
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
            actuator.append(data.qfrc_actuator.copy())
            constraint.append(data.qfrc_constraint.copy())
            error.append(abs(data.qpos - trace["qpos_before"][t]).max())
            if row[0] > maximum:
                maximum = row[0]
                if mode == "same_state":
                    peak_time = t
            peak_folder = args.output / ("GPU_peak_native_forward" if mode == "same_state"
                                        else mode + "_peak")
            save = (mode == "same_state" and t == int(np.argmax(depths)))
            if mode in ("recorded", "resolved_normal") and row[0] == maximum and row[0] > 0:
                # Only the growing-peak state survives, separate from the GPU capture.
                if peak_folder.exists():
                    shutil.rmtree(peak_folder)
                save = True
            if save:
                save_peak(env, peak_folder, args.capture, initial,
                          selection, {"world": args.world, "snapshot_world": 0,
                                      "object": object_entry, "substep": t,
                                      "elapsed_s": t * model.opt.timestep,
                                      "category": "hand_object",
                                      "normal_timeconst_s": float(model.geom_solref[
                                          env.model.geom("table").id, 0]),
                                      "scope": ("native CPU forward at measured GPU pre-step state"
                                                if mode == "same_state" else
                                                mode + " under recorded controls")})
            if mode != "same_state":
                if physics is None:
                    mujoco.mj_step(model, data)
                else:
                    for name in ("ctrl", "qfrc_applied", "xfrc_applied"):
                        target = wp.to_torch(getattr(physics.data, name))[0]
                        target.copy_(torch.as_tensor(getattr(data, name), device="cuda:0",
                                                     dtype=target.dtype))
                    physics.step()
                    n = int(wp.to_torch(physics.data.nacon)[0])
                    pairs = wp.to_torch(physics.data.contact.geom)[:n].cpu().numpy()
                    distances = wp.to_torch(physics.data.contact.dist)[:n].cpu().numpy()
                    mask = []
                    for pair in pairs:
                        bodies = set(map(int, model.geom_bodyid[pair]))
                        mask.append(env.index.object_body in bodies
                                    and bool(bodies & set(env.index.contact_bodies)))
                    gpu_depths.append(float(np.maximum(-distances[np.array(mask, dtype=bool)],
                                                       0).max(initial=0) * 1000))
        rows = np.array(rows)
        np.savez_compressed(args.output / f"{mode}.npz", contact=rows, qpos=qpos, qvel=qvel,
                            qfrc_actuator=actuator, qfrc_constraint=constraint)
        results[mode] = {"hand_object_depth_max_mm": float(rows[:, 0].max()),
                         "duration_above_2mm_s": float((rows[:, 0] > 2).sum() * model.opt.timestep),
                         "contact_normal_force_max_N": float(rows[:, 1].max()),
                         "qpos_difference_max": float(max(error)),
                         "finger_speed_max_rad_s": float(abs(np.array(qvel)[:, finger_dofs]).max())}
        if mode == "same_state":
            results[mode]["CPU_GPU_depth_difference_max_mm"] = float(
                abs(rows[:, 0] - depths[start:] * 1000).max())
            results[mode]["peak_substep"] = peak_time
        if physics is not None:
            results[mode]["GPU_contact_depth_max_mm"] = max(gpu_depths)
            results[mode]["GPU_native_depth_difference_max_mm"] = float(
                abs(rows[:, 0] - gpu_depths).max())
        print(json.dumps({"mode": mode, **results[mode]}), flush=True)
    report = {"scope": __doc__, "source_sha256": sha256(__file__), "world": args.world,
              "backend": args.backend, "physics_dt_s": model.opt.timestep,
              "step_divisor": args.step_divisor,
              "object": object_entry, "first_above_1mm_substep": int(crossed[0]),
              "replay_start_substep": start, "recorded_substeps": len(depths), "results": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.copy2(__file__, args.output / "source_at_run.py")


if __name__ == "__main__":
    main()
