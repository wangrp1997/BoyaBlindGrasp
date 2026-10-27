"""Bounded, read-only samples of actual Warp training, captured before resets.

Install before the first physics graph. The graph only copies four selected
worlds at display frequency; no actions, state, task RNG or dynamics are edited.
"""

import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .training_dashboard import atomic_json, read_json


@wp.kernel
def boundary_depths(
    count: wp.array(dtype=int), distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i), geom_body: wp.array(dtype=int),
    body_link: wp.array(dtype=int), object_body: int, table_geom: int,
    result: wp.array(dtype=float),
):
    c = wp.tid()
    if c >= count[0] or distance[c] >= 0.0:
        return
    ga, gb = geoms[c][0], geoms[c][1]
    if ga < 0 or gb < 0:
        return
    a, b = geom_body[ga], geom_body[gb]
    hand_a, hand_b = body_link[a] >= 0, body_link[b] >= 0
    kind = int(-1)
    if (a == object_body and gb == table_geom) or (b == object_body and ga == table_geom):
        kind = 0
    elif (hand_a and gb == table_geom) or (hand_b and ga == table_geom):
        kind = 1
    elif (hand_a and b == object_body) or (hand_b and a == object_body):
        kind = 2
    elif hand_a and hand_b:
        kind = 3
    if kind >= 0:
        wp.atomic_max(result, kind, -distance[c])


class ContactMonitor:
    """Collision-proxy overlap at reward boundaries; not an original-CAD certificate."""

    names = ("object_table", "hand_table", "hand_object", "hand_self")

    def __init__(self, env):
        self.env = env
        self.values = wp.zeros(4, dtype=float, device=env.physics.device)

    def sample(self):
        env, physics = self.env, self.env.physics
        d, contact = physics.data, physics.data.contact
        self.values.zero_()
        wp.launch(boundary_depths, dim=contact.dist.shape[0], device=physics.device,
                  inputs=[d.nacon, contact.dist, contact.geom, physics.model.geom_bodyid,
                          env.contacts.body_link, env.index.object_body,
                          env.reference.model.geom("table").id, self.values])
        return dict(zip(self.names, (self.values.numpy() * 1000).tolist(), strict=True))


class VideoObserver:
    def __init__(self, env, worlds, fps):
        self.worlds = torch.tensor(worlds, device=env.device, dtype=torch.long)
        steps = env.task["policy_steps"]
        stride = max(1, round(1 / (fps * env.task["physics_dt"])))
        self.indices = sorted(set([*range(stride - 1, steps, stride), steps - 1]))
        self.slots = {step: slot for slot, step in enumerate(self.indices)}
        shape = (len(self.indices), len(worlds))
        self.qpos = torch.empty((*shape, env.qpos.shape[1]), device=env.device)
        self.qvel = torch.empty((*shape, env.qvel.shape[1]), device=env.device)
        self.engaged = torch.empty(shape, dtype=torch.bool, device=env.device)

    def begin(self, env, velocity):
        pass

    def end(self, env, substep):
        if substep in self.slots:
            slot = self.slots[substep]
            self.qpos[slot].copy_(env.qpos[self.worlds])
            self.qvel[slot].copy_(env.qvel[self.worlds])
            self.engaged[slot].copy_(env.engaged[self.worlds])


class TrainingRecorder:
    def __init__(self, env, output, *, seconds=10., every_updates=25, keep=8, fps=24,
                 start_worker=True):
        if not (0 < seconds <= 15 and every_updates >= 1 and 1 <= keep <= 32 and 1 <= fps <= 30):
            raise ValueError("Invalid bounded video settings")
        if env.wrist_trace is not None or env.physics_graph is not None:
            raise ValueError("Install video observer before graph capture, without a force trace")
        self.env, self.output = env, Path(output)
        self.root = self.output / "monitor"
        self.seconds, self.every_updates, self.keep, self.fps = seconds, every_updates, keep, fps
        choices = env.variant_index.cpu().tolist()
        selected = []
        for object_id in ("011_banana", "004_sugar_box", "013_apple", "025_mug",
                          "072-b_toy_airplane"):
            if len(selected) >= min(4, env.worlds):
                break
            candidates = [i for i, v in enumerate(choices)
                          if env.bank.variants[v].object_id == object_id
                          and env.bank.variants[v].scale == 1.0]
            if candidates:
                selected.append(candidates[0])
        for i in np.linspace(0, env.worlds - 1, min(4, env.worlds), dtype=int):
            if len(selected) < min(4, env.worlds) and int(i) not in selected:
                selected.append(int(i))
        self.worlds = selected
        self.observer = VideoObserver(env, selected, fps)
        env.wrist_trace = self.observer
        self.step_limit = math.ceil(seconds / env.policy_dt)
        self.current, self.chunks, self.next_update = None, [], 0
        self.step_before = None
        self.worker = None
        (self.root / "requests").mkdir(parents=True, exist_ok=True)
        (self.root / "clips").mkdir(parents=True, exist_ok=True)
        if start_worker:
            worker_env = {**os.environ, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"}
            with (self.root / "renderer.log").open("ab") as log:
                self.worker = subprocess.Popen(
                    [sys.executable, "-m", "boya_blind_grasp.training_video", "worker",
                     "--run", str(self.output.resolve()), "--parent-pid", str(os.getpid()),
                     "--keep", str(keep)], stdout=log, stderr=subprocess.STDOUT,
                    env=worker_env, start_new_session=True,
                )
        self.state = {
            "enabled": True, "seconds": seconds, "every_updates": every_updates,
            "keep": keep, "fps": fps, "selected_worlds": selected,
            "selection": "fixed world slots chosen before training, independent of outcomes",
            "sampling": "measured post-physics qpos/qvel at display frequency; no interpolation",
            "substep_indices": self.observer.indices,
            "worker_pid": self.worker.pid if self.worker else None,
        }
        atomic_json(self.root / "state.json", self.state)

    def _frame(self, progress, action=None):
        env, worlds = self.env, self.observer.worlds
        return {
            "qpos": env.qpos[worlds].cpu().numpy().copy(),
            "qvel": env.qvel[worlds].cpu().numpy().copy(),
            "engaged": env.engaged[worlds].cpu().numpy().copy(),
            "action_score": (np.full(len(self.worlds), np.nan, dtype=np.float32)
                             if action is None else action[worlds, -1].cpu().numpy().copy()),
            **{name: getattr(env, name)[worlds].cpu().numpy().copy()
               for name in ("variant_index", "elapsed", "phase", "success", "rest_height",
                            "object_estimate", "reach_position", "active_goal")},
            "completed_updates": np.full(len(self.worlds), progress.iterations),
            **{name: getattr(env, name)[worlds].cpu().numpy().copy()
               for name in ("recovery_stage", "recovery_retries") if hasattr(env, name)},
        }

    def before_step(self, progress, action=None):
        if self.current is None:
            requests = sorted((self.root / "requests").glob("*.json"))
            request = read_json(requests[0], {}) if requests else None
            if request is not None or progress.iterations >= self.next_update:
                reason = "manual" if request is not None else "periodic"
                identifier = f"{time.time_ns()}_{reason}_u{progress.iterations:06d}"
                self.current = {
                    "id": identifier, "status": "recording", "reason": reason,
                    "requested_unix_s": (request or {}).get("requested_unix_s", time.time()),
                    "created_unix_s": time.time(), "start_progress": asdict(progress),
                    "worlds": self.worlds, "fps": self.fps,
                    "requested_duration_s": self.seconds, "captured_duration_s": 0.,
                    "source": "actual_training", "dynamics_resimulated": False,
                }
                initial = self._frame(progress, action)
                self.chunks = [{"time": np.array([0.]),
                                **{key: value[None] for key, value in initial.items()}}]
                self.next_update = progress.iterations + self.every_updates
                self._status()
                if requests:
                    requests[0].unlink(missing_ok=True)
        self.step_before = self._frame(progress, action) if self.current else None

    def after_step(self, progress):
        if self.current is None:
            return
        env, observer = self.env, self.observer
        offsets = (np.asarray(observer.indices) + 1) * env.task["physics_dt"]
        n = len(offsets)
        chunk = {
            "time": (len(self.chunks) - 1) * env.policy_dt + offsets,
            "qpos": observer.qpos.cpu().numpy().copy(),
            "qvel": observer.qvel.cpu().numpy().copy(),
            "engaged": observer.engaged.cpu().numpy().copy(),
        }
        for key in ("variant_index", "phase", "success", "rest_height", "completed_updates",
                    "object_estimate", "reach_position", "active_goal", "action_score",
                    *[name for name in ("recovery_stage", "recovery_retries")
                      if name in self.step_before]):
            updated = key in ("phase", "success", "object_estimate",
                              "reach_position", "active_goal", "recovery_stage", "recovery_retries")
            value = (getattr(env, key)[observer.worlds].cpu().numpy().copy()
                     if updated else self.step_before[key])
            chunk[key] = np.repeat(value[None], n, axis=0)
        chunk["elapsed"] = self.step_before["elapsed"][None] + offsets[:, None]
        self.chunks.append(chunk)
        self.current["captured_duration_s"] = float(chunk["time"][-1])
        self._status()
        if len(self.chunks) - 1 >= self.step_limit:
            self.export(progress)

    def _status(self):
        atomic_json(self.root / "clips" / self.current["id"] / "clip.json", self.current)

    def export(self, progress, *, interrupted=False):
        if self.current is None:
            return
        directory = self.root / "clips" / self.current["id"]
        arrays = {key: np.concatenate([row[key] for row in self.chunks]) for key in self.chunks[0]}
        temporary = directory / "motion.tmp.npz"
        np.savez_compressed(temporary, **arrays)
        temporary.replace(directory / "motion.npz")
        self.current.update(
            status="captured", end_progress=asdict(progress), partial=interrupted,
            frames=len(arrays["time"]), physics_dt=self.env.task["physics_dt"],
            policy_dt=self.env.policy_dt,
            variants=[{"object_id": v.object_id, "scale": v.scale}
                      for v in self.env.bank.variants],
        )
        self._status()
        self.current, self.chunks = None, []

    def close(self, progress):
        self.export(progress, interrupted=True)
        self.state.update(training_closed=True)
        atomic_json(self.root / "state.json", self.state)
