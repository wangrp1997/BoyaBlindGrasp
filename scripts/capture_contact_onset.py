"""Record teacher rollouts and measured rigid-contact onset at 1 ms.

The default is one rollout without PPO updates. Extra rollouts update the
teacher between batches. No action edits or physics changes. Records pre-integration state,
the controls/external forces actually used, resulting state, and GPU contact
depths at that pre-integration state. This is a new rollout, not a replay of a
historical peak. Selected worlds retain their randomized physical model fields.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.learning import TeacherPPO
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


@wp.kernel
def contact_depths(count: wp.array(dtype=int), worlds: wp.array(dtype=int),
                   geoms: wp.array(dtype=wp.vec2i), distance: wp.array(dtype=float),
                   body: wp.array(dtype=int), hand: wp.array(dtype=int),
                   selection: wp.array(dtype=int), obj: int, table: int, step: int,
                   depths: wp.array3d(dtype=float)):
    i = wp.tid()
    if i >= count[0]:
        return
    w = selection[worlds[i]]
    if w < 0:
        return
    a, b = geoms[i][0], geoms[i][1]
    if a < 0 or b < 0:
        return
    ba, bb = body[a], body[b]
    category = int(-1)
    if (ba == obj and hand[bb] != 0) or (bb == obj and hand[ba] != 0):
        category = 0
    elif (ba == obj and b == table) or (bb == obj and a == table):
        category = 1
    if category >= 0:
        wp.atomic_max(depths, step, w, category, -distance[i])


class OnsetTrace:
    def __init__(self, env, worlds):
        self.worlds = torch.tensor(worlds, device=env.device)
        shape = (env.task["policy_steps"], len(worlds))
        data = env.physics.data
        self.fields = {}
        for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            value = wp.to_torch(getattr(data, name))
            self.fields[name + "_before"] = torch.empty(
                (*shape, *value.shape[1:]), device=env.device, dtype=value.dtype)
        for name in ("qpos", "qvel", "qacc", "qfrc_actuator", "qfrc_constraint",
                     "qfrc_passive", "qfrc_bias"):
            value = wp.to_torch(getattr(data, name))
            self.fields[name + "_after"] = torch.empty(
                (*shape, *value.shape[1:]), device=env.device, dtype=value.dtype)
        selected = np.full(env.worlds, -1, dtype=np.int32)
        selected[worlds] = np.arange(len(worlds))
        self.selection = wp.array(selected, dtype=int, device=str(env.device))
        hand = np.zeros(env.reference.model.nbody, dtype=np.int32)
        hand[list(env.index.contact_bodies)] = 1
        self.hand = wp.array(hand, dtype=int, device=str(env.device))
        self.depths = wp.zeros((*shape, 2), dtype=float, device=str(env.device))
        self.index = 0

    def begin(self, env, velocity):
        for key, target in self.fields.items():
            if key.endswith("_before"):
                target[self.index].copy_(wp.to_torch(getattr(
                    env.physics.data, key.removesuffix("_before")))[self.worlds])

    def end(self, env, substep):
        data = env.physics.data
        for key, target in self.fields.items():
            if key.endswith("_after"):
                target[substep].copy_(wp.to_torch(getattr(
                    data, key.removesuffix("_after")))[self.worlds])
        wp.launch(contact_depths, data.contact.dist.shape[0], inputs=[
            data.nacon, data.contact.worldid, data.contact.geom, data.contact.dist,
            env.physics.model.geom_bodyid, self.hand, self.selection, env.index.object_body,
            env.reference.model.geom("table").id, substep, self.depths], device=str(env.device))
        self.index = (substep + 1) % env.task["policy_steps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollouts", type=int, default=1,
                        help="Update the teacher only between recorded rollouts")
    parser.add_argument("--selected-worlds", nargs="+", type=int)
    parser.add_argument("--objects", nargs="+", default=["027_skillet", "005_tomato_soup_can"])
    args = parser.parse_args()
    if args.rollouts < 1:
        parser.error("Positive rollout count required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()

    def write(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")

    def status(stage, **extra):
        write("status.json", {"stage": stage, "pid": os.getpid(),
                              "wall_seconds": time.monotonic() - started, **extra})
        print(json.dumps({"stage": stage, **extra}), flush=True)

    status("building_bank")
    config = load_config(args.config)
    config["prior"]["path"] = str(args.prior.resolve())
    config["ppo"]["worlds"] = args.worlds
    bank = ObjectBank(args.data_root, config)
    write("configuration.json", config)
    write("assets.json", bank.metadata)
    status("initializing_and_settling")
    env = WarpTask(bank, worlds=args.worlds, seed=args.seed)
    trainer = TeacherPPO(env, seed=args.seed)
    choices = env.variant_index.cpu().numpy()
    worlds = (args.selected_worlds if args.selected_worlds is not None else
              [i for i, choice in enumerate(choices)
               if bank.variants[choice].object_id in args.objects])
    if len(set(worlds)) != len(worlds) or any(w < 0 or w >= env.worlds for w in worlds):
        raise ValueError("Expected distinct valid world indices")
    if not worlds:
        raise ValueError("No requested objects in rollout")
    write("protocol.json", {"scope": __doc__, "data_root": str(args.data_root.resolve()),
                            "seed": args.seed,
                            "objects": sorted({bank.variants[choices[w]].object_id
                                               for w in worlds}),
                            "worlds": args.worlds,
                            "selected_worlds": worlds, "variants": choices[worlds].tolist(),
                            "physics_dt": env.task["physics_dt"],
                            "source_sha256": sha256(__file__),
                            "PPO_updates_between_rollouts": args.rollouts - 1})
    arrays = {"model." + k: v[worlds].cpu().numpy().copy()
              for k, v in env.model_fields.items()}
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied"):
        arrays["data." + key] = wp.to_torch(getattr(env.physics.data, key))[
            worlds].cpu().numpy().copy()
    np.savez_compressed(args.output / "initial_states.npz", **arrays)
    trace = OnsetTrace(env, worlds)
    env.wrist_trace = trace
    saved = TaskSnapshot.capture(env)
    env.physics_graph = None
    env._capture_physics()
    saved.restore(env)
    del saved
    original_step = env.step
    boundaries = []

    def recorded(action):
        trace.depths.zero_()
        result = original_step(action)
        row = len(boundaries)
        values = {name: value.cpu().numpy().copy() for name, value in trace.fields.items()}
        values["GPU_depths_m"] = trace.depths.numpy()
        values["action"] = action[worlds].cpu().numpy().copy()
        np.savez_compressed(args.output / f"step_{row:03d}.npz", **values)
        peaks = values["GPU_depths_m"].max(axis=(0, 2))
        j = int(peaks.argmax())
        boundaries.append({"boundary": row, "world": worlds[j],
                           "depth_max_mm": float(peaks[j] * 1000)})
        status("recording_teacher_rollouts", boundary=row, peak=boundaries[-1])
        return result

    env.step = recorded
    status("recording_teacher_rollouts", selected_worlds=len(worlds))
    try:
        for rollout_index in range(args.rollouts):
            batch = trainer.collect()
            if rollout_index + 1 < args.rollouts:
                trainer.update(batch)
    finally:
        write("boundaries.json", boundaries)
        shutil.copy2(__file__, args.output / "source_at_run.py")
    status("complete", recorded_boundaries=len(boundaries), PPO_updates=args.rollouts - 1)


if __name__ == "__main__":
    main()
