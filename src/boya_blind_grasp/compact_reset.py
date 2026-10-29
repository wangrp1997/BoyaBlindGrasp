"""Settle sparse resets in a smaller physics batch with the same model/state.

Static model arrays are shared read-only; randomized model fields and integration
state are gathered into persistent buffers. Only accepted integration states are
scattered back. No episode sampling, acceptance threshold or task state is changed.
"""

import copy
import time
import weakref

import torch
import warp as wp

from .reset_graph import ResetGraph
from .settling import ResetNotSettledError


class _Batch:
    """The small subset of WarpTask needed by strict reset acceptance."""

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)


class CompactReset:
    def __init__(self, env, worlds, settings, table, table_top, accepted_state):
        self.env = weakref.proxy(env)
        self.batch = batch = _Batch()
        batch.worlds, batch.device = worlds, env.device
        batch.task, batch.index, batch.bank = env.task, env.index, env.bank
        batch.reference = env.reference
        batch.physics = physics = copy.copy(env.physics)
        physics.worlds, physics.model = worlds, copy.copy(env.physics.model)
        with wp.ScopedDevice(physics.device):
            physics.data = physics.mw.make_data(
                physics.cpu_model, nworld=worlds,
                nconmax=env.config["simulation"]["contacts_per_world"],
                njmax=env.config["simulation"]["constraints_per_world"],
            )
            self.model_fields = {}
            for name in env.model_fields:
                original = getattr(env.physics.model, name)
                # Native collision filtering needs a batched mesh ID even for
                # one active world. The extra row repeats that same model.
                count = max(2, worlds) if name == "geom_dataid" and env.bank.proxies else worlds
                value = wp.empty((count, *original.shape[1:]), dtype=original.dtype)
                setattr(physics.model, name, value)
                self.model_fields[name] = wp.to_torch(value)
        batch.qpos, batch.qvel = (wp.to_torch(getattr(physics.data, name))
                                  for name in ("qpos", "qvel"))
        batch.variant_index = torch.zeros(worlds, dtype=torch.long, device=env.device)
        batch.reset_ready = torch.zeros(worlds, dtype=torch.bool, device=env.device)
        batch.settling_steps = torch.zeros(worlds, dtype=torch.long, device=env.device)
        self.accepted = {name: value[:worlds].clone() for name, value in accepted_state.items()}
        self.graph = ResetGraph(batch, settings, table, table_top, self.accepted)

    def run(self, mask, accepted_state):
        env, batch = self.env, self.batch
        selected = mask.nonzero().flatten()
        count = selected.numel()
        # Padding is independent of the selected worlds and never scattered.
        rows = torch.cat((selected, selected[-1:].expand(batch.worlds - count)))
        started = time.monotonic()
        for name, destination in self.model_fields.items():
            value = env.model_fields[name][rows]
            if destination.shape[0] != batch.worlds:
                value = value[:1].expand_as(destination)
            destination.copy_(value)
        physics = batch.physics
        physics.mw.reset_data(physics.model, physics.data)
        for name in accepted_state:
            wp.to_torch(getattr(physics.data, name)).copy_(
                wp.to_torch(getattr(env.physics.data, name))[rows])
            self.accepted[name].copy_(accepted_state[name][rows])
        batch.variant_index.copy_(env.variant_index[rows])
        batch.reset_ready.zero_()
        batch.settling_steps.zero_()
        physics.mw.forward(physics.model, physics.data)
        active = torch.arange(batch.worlds, device=env.device) < count
        try:
            self.graph.run(active, self.accepted)
            if int(wp.to_torch(physics.data.nacon)[0]) > physics.data.contact.dist.shape[0]:
                raise RuntimeError("Compact reset contact capacity exceeded")
            if bool((wp.to_torch(physics.data.nefc) > physics.data.njmax).any()):
                raise RuntimeError("Compact reset constraint capacity exceeded")
        except ResetNotSettledError as error:
            failures = [{**item, "world": int(selected[item["world"]])}
                        for item in error.failures]
            raise ResetNotSettledError(
                f"{len(failures)} objects did not settle within {self.graph.settings.maximum:g}s; "
                f"first failures: {failures[:8]}", failures=failures) from error
        finally:
            # The graph preserves accepted snapshots even when another world
            # fails; retries must retain those accepted states as well.
            for name, destination in accepted_state.items():
                destination[selected] = self.accepted[name][:count]
            env.reset_ready[selected] = batch.reset_ready[:count]
            env.settling_steps[selected] = batch.settling_steps[:count]
            env.last_reset_profile = {
                **(batch.last_reset_profile or {}),
                "implementation": "compact_cuda_graph_v1",
                "physics_worlds": batch.worlds,
                "selected_worlds": count,
                "parent_worlds": env.worlds,
                "compact_wall_seconds": time.monotonic() - started,
            }
