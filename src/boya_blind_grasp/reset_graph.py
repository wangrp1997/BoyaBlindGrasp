"""Replay strict reset acceptance in small CUDA blocks, checking every substep.

All inputs and accepted-state buffers have persistent addresses. Graph setup
restores the complete Warp data and acceptance state, so warmup is not settling.
This changes launch scheduling only; ordinary partial-reset isolation remains
owned by WarpTask.reset.
"""

import dataclasses
import time
import weakref

import numpy as np
import torch
import warp as wp

from .settling import ResetNotSettledError, within_pose_window


def _data_arrays(value):
    for field in dataclasses.fields(value):
        child = getattr(value, field.name)
        if isinstance(child, wp.array):
            yield wp.to_torch(child)
        elif dataclasses.is_dataclass(child):
            yield from _data_arrays(child)


class ResetGraph:
    block_steps = 10  # Same completion-check interval as the historical eager loop.

    def __init__(self, env, settings, table, table_top, accepted_state):
        self.env, self.settings, self.table_top = weakref.proxy(env), settings, table_top
        self.dt = env.task["physics_dt"]
        self.minimum = round(settings.minimum / self.dt)
        self.maximum = round(settings.maximum / self.dt)
        self.required = max(1, int(np.ceil(settings.hold / self.dt)))
        self.center = env.tensor(env.reference.model.geom_pos[table, :2])
        self.halfwidth = env.tensor(env.reference.model.geom_size[table, :2])
        self.remaining = torch.zeros(env.worlds, dtype=torch.bool, device=env.device)
        self.consecutive = torch.zeros(env.worlds, dtype=torch.long, device=env.device)
        self.step_count = torch.zeros((), dtype=torch.long, device=env.device)
        address = env.index.object_qpos
        self.reference = env.qpos[:, address:address + 7].clone()
        self.accepted = {name: value.clone() for name, value in accepted_state.items()}
        self.values = {name: wp.to_torch(getattr(env.physics.data, name))
                       for name in accepted_state}
        self.graph = self.warp_capture = None
        self.capture_seconds = 0.

    def _step(self):
        env, settings = self.env, self.settings
        env.physics.step()
        self.step_count.add_(1)
        address = env.index.object_qpos
        pose = env.qpos[:, address:address + 7]
        on_table = ((pose[:, 2] >= self.table_top)
                    & ((pose[:, :2] - self.center).abs() <= self.halfwidth).all(-1))
        if settings.mode == "pose_window_v1":
            stable = on_table & within_pose_window(pose, self.reference, settings)
            self.reference.copy_(torch.where(stable[:, None], self.reference, pose))
        else:
            dof = env.index.object_dof
            velocity = env.qvel[:, dof:dof + 6]
            stable = (on_table
                      & (torch.linalg.vector_norm(velocity[:, :3], dim=-1)
                         <= settings.linear_speed)
                      & (torch.linalg.vector_norm(velocity[:, 3:], dim=-1)
                         <= settings.angular_speed))
        self.consecutive.copy_(torch.where(stable, self.consecutive + 1, 0))
        newly = (self.remaining & (self.consecutive >= self.required)
                 & (self.step_count >= self.minimum))
        for name, destination in self.accepted.items():
            value = self.values[name]
            condition = newly.reshape((env.worlds,) + (1,) * (value.ndim - 1))
            destination.copy_(torch.where(condition, value, destination))
        env.settling_steps.copy_(torch.where(
            self.remaining, self.step_count, env.settling_steps))
        env.reset_ready.logical_or_(newly)
        self.remaining.logical_and_(~newly)

    def _block(self):
        for _ in range(self.block_steps):
            self._step()

    def _capture(self):
        env = self.env
        # Preserve solver/contact caches as well as integration state. No forward
        # or RNG call is needed after restore, and no setup step is accepted.
        arrays = list(_data_arrays(env.physics.data))
        arrays.extend([self.remaining, self.consecutive, self.step_count,
                       self.reference, env.settling_steps, env.reset_ready,
                       *self.accepted.values()])
        saved = [value.clone() for value in arrays]
        started = time.monotonic()
        previous_stream = wp.get_stream(env.physics.device)
        try:
            self._block()
            torch.cuda.synchronize(env.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
                wp.set_stream(stream)
                with wp.ScopedCapture(
                    stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL
                ) as capture:
                    self._block()
            self.graph, self.warp_capture = graph, capture.graph
        finally:
            wp.set_stream(previous_stream)
            for value, before in zip(arrays, saved):
                value.copy_(before)
        torch.cuda.synchronize(env.device)
        self.capture_seconds = time.monotonic() - started

    def run(self, mask, accepted_state):
        env = self.env
        self.remaining.copy_(mask)
        self.consecutive.zero_()
        self.step_count.zero_()
        address = env.index.object_qpos
        self.reference.copy_(env.qpos[:, address:address + 7])
        for name, value in accepted_state.items():
            self.accepted[name].copy_(value)
        capture_seconds = 0.
        if self.graph is None and self.maximum >= self.block_steps:
            self._capture()
            capture_seconds = self.capture_seconds
        started = time.monotonic()
        try:
            for start in range(0, self.maximum, self.block_steps):
                count = min(self.block_steps, self.maximum - start)
                if count == self.block_steps:
                    self.graph.replay()
                else:
                    for _ in range(count):
                        self._step()
                if not bool(self.remaining.any()):
                    break
            if bool(self.remaining.any()):
                velocity = env.qvel[:, env.index.object_dof:env.index.object_dof + 6]
                linear = torch.linalg.vector_norm(velocity[:, :3], dim=-1)
                angular = torch.linalg.vector_norm(velocity[:, 3:], dim=-1)
                details = [{
                    "world": world,
                    "object_id": env.bank.variants[int(env.variant_index[world])].object_id,
                    "scale": env.bank.variants[int(env.variant_index[world])].scale,
                    "linear_m_s": float(linear[world]), "angular_rad_s": float(angular[world]),
                } for world in self.remaining.nonzero().flatten().cpu().tolist()]
                raise ResetNotSettledError(
                    f"{len(details)} objects did not settle within {self.settings.maximum:g}s; "
                    f"first failures: {details[:8]}", failures=details)
        finally:
            for name, value in accepted_state.items():
                value.copy_(self.accepted[name])
            env.last_reset_profile = {
                "implementation": "cuda_graph_v1",
                "capture_wall_seconds": capture_seconds,
                "settling_wall_seconds": time.monotonic() - started,
                "substeps_submitted": int(self.step_count),
                "completion_check_interval": self.block_steps,
                "acceptance_check_interval": 1,
            }
