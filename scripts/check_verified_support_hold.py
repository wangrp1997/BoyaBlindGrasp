"""Observe actual returned reset states under five more seconds of free dynamics."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import warp as wp
from diagnose_initial_object_motion import record_contacts, window_metrics

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def capture_step(env):
    data = env.physics.data
    names = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time", "qfrc_applied",
             "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat")
    saved = {name: wp.to_torch(getattr(data, name)).clone() for name in names}
    env.physics.step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    old_stream = wp.get_stream()
    try:
        with torch.cuda.graph(graph):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            wp.set_stream(stream)
            with wp.ScopedCapture(
                stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL
            ):
                env.physics.step()
    finally:
        wp.set_stream(old_stream)
    for name, value in saved.items():
        wp.to_torch(getattr(data, name)).copy_(value)
    env.physics.mw.forward(env.physics.model, data)
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/verified_support.toml"))
    parser.add_argument("--data-root", type=Path,
                        default=Path("/mnt/public/datasets/BoyaBlindGrasp"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    torch.set_num_threads(2)
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    env = WarpTask(ObjectBank(args.data_root, config), worlds=args.worlds, seed=args.seed,
                   capture_physics=False)
    env.reset()
    print(f"Reset accepted {args.worlds} worlds", flush=True)
    graph = capture_step(env)
    data = env.physics.data
    np.savez_compressed(args.output / "accepted_world_state.npz", **{
        name: wp.to_torch(getattr(data, name)).cpu().numpy()
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time", "qfrc_applied",
                     "xfrc_applied")},
        variant_index=env.variant_index.cpu().numpy(),
        mass_multiplier=env.mass_multiplier.cpu().numpy(),
        settling_steps=env.settling_steps.cpu().numpy())
    dt = config["task"]["physics_dt"]
    steps = round(args.seconds / dt)
    motion = torch.empty((steps + 1, args.worlds, 13), device=env.device)
    counts = wp.zeros((steps, args.worlds, 3), dtype=int)
    address, dof = env.index.object_qpos, env.index.object_dof
    motion[0, :, :7], motion[0, :, 7:] = env.qpos[:, address:address + 7], env.qvel[:, dof:dof + 6]
    for step in range(steps):
        graph.replay()
        motion[step + 1, :, :7] = env.qpos[:, address:address + 7]
        motion[step + 1, :, 7:] = env.qvel[:, dof:dof + 6]
        wp.launch(record_contacts, dim=data.naconmax, inputs=[
            data.nacon, data.contact.worldid, data.contact.dist, data.contact.geom,
            env.physics.model.geom_bodyid, env.reference.model.geom("object_geom").id,
            env.reference.model.geom("table").id, step, counts])
    torch.cuda.synchronize()
    env._check_state_and_capacity()
    arrays, summary = window_metrics(motion, args.seconds, dt)
    contact_counts = wp.to_torch(counts).cpu().numpy()
    np.save(args.output / "object_motion_1ms.npy", motion.cpu().numpy())
    np.save(args.output / "contact_counts_1ms.npy", contact_counts)
    within = ((arrays["max_position_excursion_m"] <= .0005)
              & (arrays["max_rotation_excursion_deg"] <= .5))
    report = {
        "scope": __doc__, "seed": args.seed, "worlds": args.worlds,
        "reset_passed": int(env.reset_ready.sum()), "hold_seconds": args.seconds,
        "hold_within_0p5mm_0p5deg": int(within.sum()),
        "robot_object_contact_worlds": int((contact_counts[..., 1] > 0).any(0).sum()),
        "represented_variants": int(env.variant_index.unique().numel()),
        "assets": env.bank.metadata, "summary": summary,
        "script_sha256": sha256(__file__),
        "per_world": [{"world": i, "object_id": env.bank.variants[int(choice)].object_id,
                       "scale": env.bank.variants[int(choice)].scale,
                       "within_0p5mm_0p5deg": bool(within[i]),
                       **{key: float(value[i]) for key, value in arrays.items()}}
                      for i, choice in enumerate(env.variant_index.cpu().numpy())],
        "limitations": ["Five-second free holdout; no approach, policy or grasp actions.",
                        "Not a guarantee of indefinite rest or stability under hand contact."],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("per_world", "assets")}), flush=True)


if __name__ == "__main__":
    main()
