"""Explicit GPU snapshots and per-substep wrist diagnostics, outside learning."""

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp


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
        d = env.physics.data
        self.rows = torch.arange(d.njmax, device=env.device)[None, :]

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
        limit = (jacobian * wp.to_torch(d.efc.force)[:, :, None] * mask).sum(dim=1)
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
        ]
        self.values[substep].copy_(torch.stack(columns, dim=-1))


def enable_wrist_trace(env):
    """Rebuild the graph once; no trace work enters the ordinary task path."""
    env.wrist_trace = WristTrace(env)
    env.physics_graph = None
    if env.capture_physics:
        saved = TaskSnapshot.capture(env)
        env._capture_physics()
        saved.restore(env)
    return env.wrist_trace
