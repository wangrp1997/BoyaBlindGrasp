"""Explicit GPU snapshots and per-substep wrist diagnostics, outside learning."""

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .robot import MIMIC_JOINTS


def _arrays(value, prefix):
    for field in dataclasses.fields(value):
        child = getattr(value, field.name)
        name = f"{prefix}.{field.name}"
        if isinstance(child, wp.array):
            yield name, wp.to_torch(child)
        elif dataclasses.is_dataclass(child):
            yield from _arrays(child, name)


def task_arrays(env):
    """Include derived/cache arrays as well as the integration state.

    Restoring does not call forward(), which changes solver/warmstart data.
    Copy into existing allocations so captured CUDA graph pointers stay valid.
    """
    values = dict(_arrays(env.physics.data, "data"))
    values.update(
        {
            f"task.{key}": value
            for key, value in vars(env).items()
            if isinstance(value, torch.Tensor)
            and not any(n > 1 and stride == 0 for n, stride in zip(value.shape, value.stride()))
        }
    )
    values.update({f"model.{key}": value for key, value in env.model_fields.items()})
    values.update(
        {
            f"model_static.{key}": wp.to_torch(getattr(env.physics.model, key))
            for key in ("jnt_solref", "jnt_solimp", "jnt_margin", "dof_damping")
        }
    )
    values["contacts.any"] = wp.to_torch(env.contacts.any)
    values["contacts.inner"] = wp.to_torch(env.contacts.inner)
    pool = getattr(env, "_prepared_reset", None)
    if pool is not None:
        # Fresh queued episodes are part of future task state. Include the
        # allocated buffer so restoring RNG/cursor cannot expose different draws.
        values.update({f"prepared_reset.{key}": value
                       for key, value in task_arrays(pool.source).items()})
    return values


class TaskSnapshot:
    """Full allocated task state for fixed-action replay, not a PPO checkpoint."""

    def __init__(self, values, generator, metadata):
        self.values, self.generator, self.metadata = values, generator, metadata

    @staticmethod
    def identity(env):
        payload = {
            "worlds": env.worlds,
            "evaluation": env.evaluation,
            "configuration": env.config,
            "assets": env.bank.metadata,
        }
        pool = getattr(env, "_prepared_reset", None)
        if pool is not None:
            payload["prepared_reset_worlds"] = pool.worlds
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @classmethod
    @torch.no_grad()
    def capture(cls, env):
        return cls(
            {key: value.clone() for key, value in task_arrays(env).items()},
            env.generator.get_state().clone(),
            {
                "schema": 1,
                "identity": cls.identity(env),
                "worlds": env.worlds,
                "evaluation": env.evaluation,
                "scope": "Warp data, mutable task tensors, model fields and RNG; fixed actions",
                "configuration": copy.deepcopy(env.config),
                "assets": copy.deepcopy(env.bank.metadata),
            },
        )

    @torch.no_grad()
    def restore(self, env):
        if self.metadata["schema"] != 1 or self.metadata["identity"] != self.identity(env):
            raise ValueError("Snapshot task/assets/configuration differ")
        destinations = task_arrays(env)
        if destinations.keys() != self.values.keys() or any(
            destinations[key].shape != value.shape or destinations[key].dtype != value.dtype
            for key, value in self.values.items()
        ):
            raise ValueError("Snapshot field layout differs")
        for key, value in self.values.items():
            destinations[key].copy_(value)
        env.generator.set_state(self.generator.cpu())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            metadata=np.array(json.dumps(self.metadata)),
            generator=self.generator.cpu().numpy(),
            **{key: value.cpu().numpy() for key, value in self.values.items()},
        )

    @classmethod
    def load(cls, path, device):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            generator = torch.tensor(data["generator"].copy(), dtype=torch.uint8)
            values = {
                key: torch.tensor(data[key].copy(), device=device)
                for key in data.files
                if key not in ("metadata", "generator")
            }
        return cls(values, generator, metadata)


class WristTrace:
    """Trace dynamic forces at the pre-integration state and resulting motion.

    Both sparse and dense Jacobian layouts are supported. Constraint forces
    are separated using the solver Jacobian, without estimating torque from
    angle violations or changing the production solver.
    """

    names = (
        "q_before",
        "velocity_before",
        "command",
        "command_velocity",
        "q_after",
        "velocity_after",
        "acceleration",
        "actuator_torque",
        "applied_torque",
        "passive_torque",
        "bias_torque",
        "constraint_torque",
        "limit_torque",
        "contact_torque",
        "equality_torque",
    )

    def __init__(self, env):
        self.values = torch.zeros(
            (env.task["policy_steps"], env.worlds, 2, len(self.names)), device=env.device
        )
        self.before = torch.zeros((env.worlds, 2, 4), device=env.device)
        self.dofs, self.qpos = env.palm_dofs[-2:], env.palm_qpos[-2:]
        self.joints = env.tensor(
            [env.reference.model.joint(n).id for n in ("FAJ3", "FAJ1")], dtype=torch.long
        )
        self.dof_ids = [int(value) for value in self.dofs.detach().cpu().tolist()]
        d = env.physics.data
        self.rows = torch.arange(d.njmax, device=env.device)[None, :]
        model = env.reference.model
        self.mimic_pairs = [
            (
                int(model.joint(child).qposadr[0]),
                int(model.joint(parent).qposadr[0]),
            )
            for child, parent in MIMIC_JOINTS
        ]
        self.mimic_error = torch.zeros((env.task["policy_steps"], env.worlds), device=env.device)
        self.jacobian_nnz_excess = torch.zeros((), dtype=torch.long, device=env.device)

    def begin(self, env, velocity):
        self.before.copy_(
            torch.stack(
                (
                    env.qpos[:, self.qpos],
                    env.qvel[:, self.dofs],
                    env.palm_command[:, -2:],
                    velocity[:, -2:],
                ),
                dim=-1,
            )
        )

    def end(self, env, substep):
        d = env.physics.data
        types, ids = wp.to_torch(d.efc.type), wp.to_torch(d.efc.id)
        active = self.rows < wp.to_torch(d.nefc)[:, None]
        mask = (
            active[:, :, None]
            & (types[:, :, None] == 3)
            & (ids[:, :, None] == self.joints[None, None, :])
        )
        jacobian = wp.to_torch(d.efc.J)
        if env.physics.model.is_sparse:
            # Hinge limit rows have exactly one stored Jacobian entry.
            address = wp.to_torch(d.efc.J_rowadr).long().clamp(0, jacobian.shape[-1] - 1)
            jacobian = jacobian[:, 0].gather(1, address)[:, :, None]
            column = wp.to_torch(d.efc.J_colind)[:, 0].gather(1, address)[:, :, None]
            mask &= column == self.dofs[None, None, :]
        else:
            jacobian = jacobian[:, :, self.dofs]
        limit = (jacobian * wp.to_torch(d.efc.force)[:, :, None]).masked_fill(~mask, 0).sum(1)
        contact = self._row_torque(env, (5, 6, 7))
        equality = self._row_torque(env, (0,))
        mimic = torch.zeros(env.worlds, device=env.device)
        for child, parent in self.mimic_pairs:
            mimic = torch.maximum(mimic, (env.qpos[:, child] - env.qpos[:, parent]).abs())
        self.mimic_error[substep].copy_(mimic)
        columns = [self.before[..., i] for i in range(4)] + [
            env.qpos[:, self.qpos],
            env.qvel[:, self.dofs],
            *[
                wp.to_torch(getattr(d, name))[:, self.dofs]
                for name in (
                    "qacc",
                    "qfrc_actuator",
                    "qfrc_applied",
                    "qfrc_passive",
                    "qfrc_bias",
                    "qfrc_constraint",
                )
            ],
            limit,
            contact,
            equality,
        ]
        self.values[substep].copy_(torch.stack(columns, dim=-1))

    def _row_torque(self, env, type_ids):
        """Map selected constraint rows onto the two wrist DoFs.

        Joint-limit rows are handled separately: a limit row has one Jacobian
        entry. Contact and equality rows can have several, so every stored
        nonzero whose column is a wrist DoF contributes. MuJoCo constraint
        types used here are equality=0 and contacts=5, 6, 7.
        """
        d = env.physics.data
        types = wp.to_torch(d.efc.type)
        active = self.rows < wp.to_torch(d.nefc)[:, None]
        selected = torch.zeros_like(active)
        for type_id in type_ids:
            selected |= types == type_id
        mask = active & selected
        force = wp.to_torch(d.efc.force)
        jacobian = wp.to_torch(d.efc.J)
        if not env.physics.model.is_sparse:
            dense = jacobian[:, :, self.dofs]
            return (dense * force[:, :, None]).masked_fill(~mask[:, :, None], 0).sum(1)
        values, columns = jacobian[:, 0], wp.to_torch(d.efc.J_colind)[:, 0]
        row_address = wp.to_torch(d.efc.J_rowadr).long()
        row_count = wp.to_torch(d.efc.J_rownnz).long()
        width = min(values.shape[-1], columns.shape[-1])
        torque = torch.zeros((env.worlds, len(self.dof_ids)), device=env.device)
        if width == 0:
            return torque
        # force is one value per constraint row. Sparse addresses index J, not force.
        # A fixed window stays valid inside a captured CUDA graph.
        for offset in range(24):
            address = (row_address + offset).clamp(0, width - 1)
            valid = mask & (row_count > offset)
            entry = (values.gather(1, address) * force).masked_fill(~valid, 0)
            column = columns.gather(1, address)
            for index, dof in enumerate(self.dof_ids):
                torque[:, index] = torque[:, index] + entry.masked_fill(column != dof, 0).sum(1)
        observed = row_count.masked_fill(~mask, 0)
        # Keep the accumulator allocation alive through CUDA graph capture.
        # Rebinding it can free the graph's first input and let later temporary
        # tensors reuse that address, corrupting subsequent replay statistics.
        self.jacobian_nnz_excess.copy_(torch.maximum(
            self.jacobian_nnz_excess, (observed - 24).clamp(min=0).max()
        ))
        return torque


def enable_wrist_trace(env):
    """Rebuild the graph once; no trace work enters the ordinary task path."""
    env.wrist_trace = WristTrace(env)
    env.physics_graph = None
    if env.capture_physics:
        saved = TaskSnapshot.capture(env)
        env._capture_physics()
        saved.restore(env)
        env.wrist_trace.jacobian_nnz_excess.zero_()
    return env.wrist_trace
