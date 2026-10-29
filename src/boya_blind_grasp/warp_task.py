"""Batched device task and eight-axis palm control on MuJoCo Warp + Torch CUDA.

All policy-time state, randomization, contact masks, reward, history and reset
remain on device. CPU snapshots are explicit diagnostics, outside the rollout.
"""

import copy

import mujoco
import numpy as np
import torch
import warp as wp

from .arm_reaching import arm_reach_mode
from .device_contacts import DeviceContacts
from .episode_failure import FailureEnd, FailureRegion
from .episode_failure_device import hand_object_contacts, object_floor_contacts
from .robot import HOME
from .settling import ResetNotSettledError, Settling, spawn_clearance, within_pose_window
from .support_poses import reset_pose_attempts
from .task import BODY_FIELDS, GEOM_FIELDS, PaperTaskEnv
from .tensor_math import (
    bound_norm,
    euler_xyz_quat,
    quat_to_matrix,
    rotation_log,
    saturated_dls,
    yaw_support_quat,
)
from .warp_backend import WarpPhysics


class _PalmPlanner:
    """Derived command kinematics, recomputed before every optional IK solve.

    This data never advances dynamics or shares integration arrays with physics.
    It needs no snapshot/reset state: qpos is overwritten from the current task
    before use, and kinematics/com_pos rebuild all fields consumed by palm IK.
    """

    def __init__(self, env):
        with wp.ScopedDevice(env.physics.device):
            self.data = env.physics.mw.make_data(
                env.reference.model, nworld=env.worlds, nconmax=1, njmax=1
            )
        self.qpos = wp.to_torch(self.data.qpos)
        self.position = wp.to_torch(self.data.site_xpos)[:, env.index.palm_site]
        self.rotation = wp.to_torch(self.data.site_xmat)[:, env.index.palm_site]
        self.cdof = wp.to_torch(self.data.cdof)
        self.subtree_com = wp.to_torch(self.data.subtree_com)

    def update(self, env):
        self.qpos.copy_(env.qpos)
        self.qpos[:, env.palm_qpos] = env.palm_command
        with wp.ScopedDevice(env.physics.device):
            env.physics.mw.kinematics(env.physics.model, self.data)
            env.physics.mw.com_pos(env.physics.model, self.data)


class WarpTask:
    def __init__(
        self, bank, worlds=8, *, device="cuda:0", seed=0, evaluation=False, capture_physics=True,
        capture_reset=None, compact_reset=True, prepared_reset_worlds=0,
    ):
        if worlds < 1:
            raise ValueError("Positive number of worlds required")
        if prepared_reset_worlds < 0:
            raise ValueError("Prepared reset world count must be nonnegative")
        self.bank, self.config = bank, bank.config
        self.task, self.randomization = self.config["task"], self.config["randomization"]
        self.worlds, self.device, self.evaluation = worlds, torch.device(device), evaluation
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.reference = PaperTaskEnv(bank, evaluation=evaluation, seed=seed)
        self.reference.reset(variant=0, randomize=False)
        self.index = self.reference.index
        fields = (
            *GEOM_FIELDS,
            *BODY_FIELDS,
            "geom_dataid",
            "geom_matid",
            "dof_invweight0",
            "actuator_gainprm",
            "actuator_biasprm",
        )
        physics_model = self.reference.model
        batch_sizes = {field: worlds for field in fields}
        if bank.proxies:
            physics_model = copy.copy(physics_model)
            physics_model.geom_contype[list(bank.proxies.geoms)] = 1
            physics_model.geom_conaffinity[list(bank.proxies.geoms)] = 3
            # Native missing-mesh filtering is enabled for batched mesh IDs.
            batch_sizes["geom_dataid"] = max(2, worlds)
        self.physics = WarpPhysics(
            physics_model,
            self.reference.data,
            worlds,
            device,
            batch_sizes=batch_sizes,
            contacts_per_world=self.config["simulation"]["contacts_per_world"],
            constraints_per_world=self.config["simulation"]["constraints_per_world"],
            collision_kernel=self.config["simulation"].get("warp_collision_kernel", "legacy"),
        )
        # Use one CUDA stream for Warp kernels and zero-copy Torch tensor views.
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))
        self.contacts = DeviceContacts(self.physics, self.reference.surfaces, self.index,
                                       object_meshes=[v.mesh_id for v in bank.variants])
        d, m = self.physics.data, self.physics.model
        self.qpos, self.qvel, self.ctrl = (
            wp.to_torch(getattr(d, name)) for name in ("qpos", "qvel", "ctrl")
        )
        self.site_position = wp.to_torch(d.site_xpos)[:, self.index.palm_site]
        self.site_rotation = wp.to_torch(d.site_xmat)[:, self.index.palm_site]
        self.object_position = wp.to_torch(d.xpos)[:, self.index.object_body]
        self.cdof = wp.to_torch(d.cdof)
        self.subtree_com = wp.to_torch(d.subtree_com)
        model = self.reference.model
        body = int(model.site_bodyid[self.index.palm_site])
        self.palm_root = int(model.body_rootid[body])
        self.palm_dofs = self.tensor(self.index.palm_dofs, dtype=torch.long)
        self.palm_qpos = self.tensor(self.index.palm_qpos, dtype=torch.long)
        self.palm_act = self.tensor(self.index.palm_act, dtype=torch.long)
        self.finger_qpos = self.tensor(self.index.finger_qpos, dtype=torch.long)
        self.finger_act = self.tensor(self.index.finger_act, dtype=torch.long)
        self.robot_act = torch.cat((self.palm_act, self.finger_act))
        self.robot_qpos = torch.cat((self.palm_qpos, self.finger_qpos))
        self.robot_dofs = torch.cat(
            (self.palm_dofs, self.tensor(self.index.finger_dofs, dtype=torch.long))
        )
        self.robot_force_low = self.tensor(
            np.where(model.actuator_forcelimited, model.actuator_forcerange[:, 0], -np.inf)
        )[self.robot_act]
        self.robot_force_high = self.tensor(
            np.where(model.actuator_forcelimited, model.actuator_forcerange[:, 1], np.inf)
        )[self.robot_act]
        self.applied_force = wp.to_torch(d.qfrc_applied)
        self.finger_limits = self.tensor(self.index.finger_limits)
        self.link_weights = self.tensor(self.reference.link_weights)
        self.palm_limits = self.tensor(self.reference.palm.limits)
        self.home = self.tensor(HOME)
        self.palm_speed = self.tensor(self.reference.palm.speed)
        self.eye6 = torch.eye(6, device=self.device).expand(worlds, 6, 6)
        self.eye8 = torch.eye(8, device=self.device).expand(worlds, 8, 8)
        self.model_fields = {name: wp.to_torch(getattr(m, name)) for name in fields}
        self.model_defaults = {name: value[0].clone() for name, value in self.model_fields.items()}
        self.variant_geom = {
            name: self.tensor(np.stack([v.geom[name] for v in bank.variants]))
            for name in GEOM_FIELDS
        }
        self.proxy_mesh = self.proxy_geom = None
        if bank.proxies:
            self.proxy_mesh = self.tensor(bank.proxies.mesh_ids, dtype=torch.int32)
            self.proxy_geom = {name: self.tensor(values)
                               for name, values in bank.proxies.geometry.items()}
        self.variant_body = {
            name: self.tensor(np.stack([v.body[name] for v in bank.variants]))
            for name in BODY_FIELDS
        }
        self.variant_inverse = self.tensor(np.stack([v.dof_invweight for v in bank.variants]))
        self.variant_mesh = self.tensor([v.mesh_id for v in bank.variants], dtype=torch.int32)
        self.variant_material = self.tensor(
            [v.material_id for v in bank.variants], dtype=torch.int32
        )
        self.support_quaternions = (
            None if bank.support_quaternions is None else self.tensor(bank.support_quaternions)
        )
        self.support_pose_counts = (
            self.tensor(bank.support_pose_counts, dtype=torch.long)
            if bank.support_pose_counts is not None else None
        )
        self.support_pose_index = (
            torch.zeros(worlds, dtype=torch.long, device=self.device)
            if self.support_pose_counts is not None else None
        )
        self.support_pose_rejections = (
            torch.zeros(worlds, dtype=torch.long, device=self.device)
            if self.support_pose_counts is not None else None
        )
        support_vertices = (bank.proxies.support_vertices if bank.proxies
                            else [v.vertices for v in bank.variants])
        vertex_count = max(len(v) for v in support_vertices)
        padded = np.zeros((len(bank.variants), vertex_count, 3), dtype=np.float32)
        self.vertex_valid = torch.zeros(
            (len(bank.variants), vertex_count), dtype=torch.bool, device=self.device
        )
        for i, vertices in enumerate(support_vertices):
            padded[i, :len(vertices)] = vertices
            self.vertex_valid[i, :len(vertices)] = True
        self.vertices = self.tensor(padded)
        self.initial_qpos = self.tensor(self.reference.data.qpos)
        self.initial_ctrl = self.tensor(self.reference.data.ctrl)
        # Start reset settling from the named home/open pose, not a previous episode.
        self.initial_qpos[self.palm_qpos] = self.home
        self.initial_qpos[self.finger_qpos] = self.tensor(self.reference.open_pose)
        self.open_pose = self.tensor(self.reference.open_pose)
        self.finger_drive = self.reference.finger_drive
        self.palm_command = self.ctrl[:, self.palm_act].clone()
        self.palm_planner = (
            _PalmPlanner(self)
            if self.reference.palm.ik_reference in ("command", "command_margin") else None
        )
        self.palm_command_limits = (
            self.tensor(self.reference.palm.command_limits)
            if self.reference.palm.ik_reference == "command_margin" else None
        )
        self.arm_tracking_limits = (
            self.tensor(self.reference.palm.arm_tracking_limits)
            if self.reference.palm.arm_tracking_limits is not None else None
        )
        self.finger_command = self.ctrl[:, self.finger_act].clone()
        if self.finger_drive.enabled:
            self.finger_command[:] = self.open_pose
        self.finger_velocity = torch.zeros_like(self.finger_command)
        self.finger_motor = None
        if self.finger_drive.limited_velocity:
            from .finger_drive_device import LimitedFingerMotor

            self.finger_motor = LimitedFingerMotor(self)
        elif self.finger_drive.implicit_velocity:
            from .finger_drive_device import ImplicitFingerMotor

            self.finger_motor = ImplicitFingerMotor(self)
        self.active_target = self.finger_command.clone()
        self.active_goal = self.tensor(self.reference.reach_position).expand(worlds, 3).clone()
        self.capture_physics, self.physics_graph = capture_physics, None
        self.capture_reset = capture_physics if capture_reset is None else bool(capture_reset)
        self._reset_graph = self._reset_graph_key = None
        self.compact_reset = bool(compact_reset)
        self._compact_resets = {}
        self._compact_reset_key = None
        self.last_reset_profile = None
        self.wrist_trace = None
        self.phase = torch.zeros(worlds, dtype=torch.bool, device=self.device)
        self.engaged = torch.zeros_like(self.phase)
        self.success = torch.zeros_like(self.phase)
        self.elapsed = torch.zeros(worlds, device=self.device)
        self.hold_time = torch.zeros_like(self.elapsed)
        self.physics_steps = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.hold_steps = torch.zeros_like(self.physics_steps)
        self.wrist_violation = torch.zeros(worlds, device=self.device)
        self.attempts = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.variant_index = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.mass_multiplier = torch.ones(worlds, device=self.device)
        self.gain_multiplier = torch.ones_like(self.mass_multiplier)
        self.speed_multiplier = torch.ones_like(self.mass_multiplier)
        self.history_q = torch.zeros((worlds, 5, 16), device=self.device)
        self.history_error = torch.zeros_like(self.history_q)
        self.home_rotation = self.tensor(self.reference.reach_rotation).expand(worlds, 3, 3).clone()
        self.reach_position = self.tensor(self.reference.reach_position).expand(worlds, 3).clone()
        self.lift_position = self.tensor(self.reference.lift_position).expand(worlds, 3).clone()
        self.object_estimate = self.object_position.clone()
        if arm_reach_mode(self.task) != "initial_estimate":
            self.reach_offset_world = self.object_estimate - self.reach_position
        if arm_reach_mode(self.task) == "guarded_reacquire_v1":
            from .arm_recovery import RecoverySettings, initial_state

            self.recovery_settings = RecoverySettings.from_task(self.task)
            state = initial_state(self.object_estimate.cpu().numpy(),
                                  self.reach_position.cpu().numpy())
            for name, value in state.items():
                setattr(self, "recovery_" + name,
                        torch.as_tensor(value, device=self.device).clone())
            self.recovery_contact_bodies = torch.zeros(
                self.reference.model.nbody, dtype=torch.int32, device=self.device)
            self.recovery_contact_bodies[list(self.index.contact_bodies)] = 1
        self.goal = self.tensor(self.reference.goal).expand(worlds, 3).clone()
        self.rest_height = torch.full((worlds,), self.reference.rest_height, device=self.device)
        # Legacy configs keep their historical field layout for saved replay.
        self.reset_ready = self.settling_steps = None
        if Settling.from_task(self.task).mode != "fixed":
            self.reset_ready = torch.ones(worlds, dtype=torch.bool, device=self.device)
            self.settling_steps = torch.full(
                (worlds,), self.reference.settling_steps, dtype=torch.long, device=self.device
            )
        self.prior = self.reference.prior
        if self.prior:
            self.prior_mean, self.prior_basis = (
                self.tensor(self.prior.mean),
                self.tensor(self.prior.basis),
            )
        self.history_q[:] = self.qpos[:, self.finger_qpos].unsqueeze(1)
        self.history_error[:] = (self.qpos[:, self.finger_qpos] - self.finger_command).unsqueeze(1)
        self.failure_settings = FailureEnd.from_task(self.task)
        if self.failure_settings.enabled:
            self.failure_region = FailureRegion.from_bank(bank)
            self.failure_radii = self.tensor(self.failure_region.object_radii)
            self.failure_elapsed = torch.zeros(worlds, device=self.device)
            self.failure_pending = torch.zeros(worlds, dtype=torch.long, device=self.device)
            self.failure_reason = torch.zeros_like(self.failure_pending)
            self.failure_floor_contact = torch.zeros(worlds, dtype=torch.int32, device=self.device)

        self._prepared_reset = None
        if prepared_reset_worlds:
            from .prepared_reset import PreparedReset

            if evaluation:
                raise ValueError("Prepared reset sampling is for randomized training only")
            self._prepared_reset = PreparedReset(self, prepared_reset_worlds)

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=self.device)

    @property
    def policy_dt(self):
        return self.task["physics_dt"] * self.task["policy_steps"]

    def uniform(self, shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _assign(self, name, index, values, mask):
        destination = self.model_fields[name][:, index]
        if destination.shape[0] != self.worlds:
            values = values.expand_as(destination)
        else:
            values = values.reshape(destination.shape)
        condition = mask.reshape((self.worlds,) + (1,) * (destination.ndim - 1))
        destination.copy_(torch.where(condition, values, destination))

    def _place_reset_object(self, mask, choices, xy, euler, support_pose):
        if self.support_pose_counts is not None:
            counts = self.support_pose_counts[choices]
            if support_pose is None:
                indices = (self.uniform((self.worlds,)) * counts).long()
            else:
                indices = torch.as_tensor(
                    support_pose, device=self.device).long().expand(self.worlds)
                if bool((mask & ((indices < 0) | (indices >= counts))).any()):
                    raise ValueError("Support pose index outside this variant's pool")
                indices = torch.where(mask, indices, 0)
            self.support_pose_index.copy_(torch.where(mask, indices, self.support_pose_index))
            quat = yaw_support_quat(euler[:, 2], self.support_quaternions[choices, indices])
        else:
            quat = (
                euler_xyz_quat(euler) if self.support_quaternions is None
                else yaw_support_quat(euler[:, 2], self.support_quaternions[choices])
            )
        rotation = quat_to_matrix(quat)
        vertex_z = (self.vertices[choices] * rotation[:, None, 2, :]).sum(-1)
        bottom = vertex_z.masked_fill(~self.vertex_valid[choices], torch.inf).min(-1).values
        table = self.reference.model.geom("table").id
        table_top = (
            self.reference.model.geom_pos[table, 2] + self.reference.model.geom_size[table, 2]
        )
        position = torch.cat((xy, (table_top - bottom + spawn_clearance(self.task))[:, None]), -1)
        address = self.index.object_qpos
        self.qpos[:, address : address + 7] = torch.where(
            mask[:, None], torch.cat((position, quat), -1), self.qpos[:, address : address + 7]
        )

    @torch.no_grad()
    def reset(self, mask=None, *, randomize=True, variant=None, support_pose=None):
        mask = (
            torch.ones(self.worlds, dtype=torch.bool, device=self.device)
            if mask is None
            else torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        )
        if mask.shape != (self.worlds,):
            raise ValueError("Reset mask must have one entry per world")
        if not bool(mask.any()):
            return self.observations()
        if support_pose is not None and self.support_pose_counts is None:
            raise ValueError("Explicit support pose requires the multi-pose mode")
        if (self._prepared_reset is not None and variant is None and support_pose is None
                and randomize and not self.evaluation):
            return self._prepared_reset.run(mask)
        self.last_reset_profile = None
        if self.reset_ready is not None:
            self.reset_ready.masked_fill_(mask, False)
        randomized = randomize and not self.evaluation
        choices = (
            torch.randint(
                len(self.bank.variants),
                (self.worlds,),
                device=self.device,
                generator=self.generator,
            )
            if variant is None
            else torch.as_tensor(variant, device=self.device).long().expand(self.worlds)
        )
        self.variant_index.copy_(torch.where(mask, choices, self.variant_index))
        choices = self.variant_index
        for name in ("mass_multiplier", "gain_multiplier", "speed_multiplier"):
            low, high = self.randomization[name]
            value = low + (high - low) * self.uniform((self.worlds,)) if randomized else 1.0
            current = getattr(self, name)
            current.copy_(torch.where(mask, value, current))
        body = self.index.object_body
        for name, values in self.variant_body.items():
            value = values[choices]
            if name in ("body_mass", "body_inertia", "body_subtreemass"):
                value = value * self.mass_multiplier.reshape(
                    (self.worlds,) + (1,) * (value.ndim - 1)
                )
            elif name == "body_invweight0":
                value = value / self.mass_multiplier[:, None]
            self._assign(name, body, value, mask)
        total = (
            self.model_defaults["body_subtreemass"][0]
            - self.model_defaults["body_subtreemass"][body]
            + self.model_fields["body_mass"][:, body]
        )
        self._assign("body_subtreemass", 0, total, mask)
        inverse = self.variant_inverse[choices] / self.mass_multiplier[:, None]
        self._assign(
            "dof_invweight0", slice(self.index.object_dof, self.index.object_dof + 6), inverse, mask
        )
        source_geoms = (self.bank.object_geoms[1:] if self.bank.proxies
                        else self.bank.object_geoms)
        for geom in source_geoms:
            for name, values in self.variant_geom.items():
                self._assign(name, geom, values[choices], mask)
            self._assign("geom_dataid", geom, self.variant_mesh[choices], mask)
            self._assign("geom_matid", geom, self.variant_material[choices], mask)
        if self.bank.proxies:
            for slot, geom in enumerate(self.bank.proxies.geoms):
                for name, values in self.proxy_geom.items():
                    self._assign(name, geom, values[choices, slot], mask)
                self._assign("geom_dataid", geom, self.proxy_mesh[choices, slot], mask)
        for name in ("actuator_gainprm", "actuator_biasprm"):
            values = self.model_defaults[name][self.finger_act].unsqueeze(0)
            if not self.finger_drive.enabled:
                values = values * self.gain_multiplier[:, None, None]
            destination = self.model_fields[name]
            # Advanced indexing returns a copy; assign it back deliberately.
            destination[:, self.finger_act] = torch.where(
                mask[:, None, None], values, destination[:, self.finger_act]
            )
        d = self.physics.data
        state_fields = (
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "qacc_warmstart",
            "time",
            "qfrc_applied",
            "xfrc_applied",
            "eq_active",
            "mocap_pos",
            "mocap_quat",
        )
        # Settling a subset must not advance the other episodes. Save integration
        # state on device, settle, and restore untouched worlds before forward().
        preserved = {name: wp.to_torch(getattr(d, name)).clone() for name in state_fields}
        self.physics.mw.reset_data(self.physics.model, d, wp.from_torch(mask))
        self.qpos.copy_(torch.where(mask[:, None], self.initial_qpos, self.qpos))
        self.ctrl.copy_(torch.where(mask[:, None], self.initial_ctrl, self.ctrl))
        xy = self.tensor(self.task["spawn_xy"]).expand(self.worlds, 2).clone()
        euler = torch.zeros((self.worlds, 3), device=self.device)
        if randomized:
            xy += (self.uniform((self.worlds, 2)) * 2 - 1) * self.tensor(
                self.task["spawn_halfwidth"]
            )
            euler[:, :2] = (self.uniform((self.worlds, 2)) * 2 - 1) * self.randomization[
                "roll_pitch_halfwidth"
            ]
            euler[:, 2] = (self.uniform((self.worlds,)) * 2 - 1) * self.randomization[
                "object_yaw_halfwidth"
            ]
        self._place_reset_object(mask, choices, xy, euler, support_pose)
        table = self.reference.model.geom("table").id
        table_top = (
            self.reference.model.geom_pos[table, 2] + self.reference.model.geom_size[table, 2]
        )
        self.physics.mw.forward(self.physics.model, d)
        settings = Settling.from_task(self.task)
        completed = False
        try:
            if settings.mode == "fixed":
                for _ in range(round(settings.minimum / self.task["physics_dt"])):
                    self.physics.step()
            else:
                remaining = mask.clone()
                profiles = []
                attempts = reset_pose_attempts(self.task, support_pose)
                if self.support_pose_rejections is not None:
                    self.support_pose_rejections.masked_fill_(mask, 0)
                for attempt in range(attempts):
                    if attempt:
                        # Retry only a rejected initial orientation. Object,
                        # location, mass, gains and speed multipliers are retained.
                        self.physics.mw.reset_data(self.physics.model, d, wp.from_torch(remaining))
                        self.qpos.copy_(torch.where(
                            remaining[:, None], self.initial_qpos, self.qpos))
                        self.ctrl.copy_(torch.where(
                            remaining[:, None], self.initial_ctrl, self.ctrl))
                        if randomized:
                            euler[:, 2] = ((self.uniform((self.worlds,)) * 2 - 1)
                                           * self.randomization["object_yaw_halfwidth"])
                        self._place_reset_object(remaining, choices, xy, euler, None)
                        self.physics.mw.forward(self.physics.model, d)
                    try:
                        self._settle_reset(remaining, preserved, table, table_top, settings)
                    except ResetNotSettledError as error:
                        rejected = remaining & ~self.reset_ready
                        if self.support_pose_rejections is not None:
                            self.support_pose_rejections.add_(rejected.long())
                        profiles.append({**(self.last_reset_profile or {}),
                                         "rejected_worlds": int(rejected.sum()),
                                         "first_failures": (error.failures or [])[:8]})
                        remaining = rejected
                        if attempt + 1 == attempts:
                            raise
                    else:
                        profiles.append({**(self.last_reset_profile or {}), "rejected_worlds": 0})
                        break
                if self.support_pose_counts is not None:
                    self.last_reset_profile = {
                        **(self.last_reset_profile or {}),
                        "support_pose_mode": self.task["spawn_orientation"],
                        "pose_attempt_rounds": len(profiles),
                        "pose_rejected_proposals": int(self.support_pose_rejections[mask].sum()),
                        "pose_attempt_profiles": profiles,
                        "capture_wall_seconds": sum(row.get("capture_wall_seconds", 0.)
                                                    for row in profiles),
                        "settling_wall_seconds": sum(row.get("settling_wall_seconds", 0.)
                                                     for row in profiles),
                    }
            completed = True
        finally:
            # Even a failed partial reset must preserve the other episodes.
            if not completed and self.reset_ready is not None:
                self.reset_ready.masked_fill_(mask, False)
            for name, before in preserved.items():
                value = wp.to_torch(getattr(d, name))
                if settings.mode == "fixed" or not completed:
                    condition = mask.reshape((self.worlds,) + (1,) * (value.ndim - 1))
                    value.copy_(torch.where(condition, value, before))
                else:
                    value.copy_(before)
            if not completed:
                self.physics.mw.forward(self.physics.model, d)
        wp.to_torch(d.time).masked_fill_(mask, 0)
        self.physics.mw.forward(self.physics.model, d)
        self.elapsed.masked_fill_(mask, 0)
        self.hold_time.masked_fill_(mask, 0)
        self.physics_steps.masked_fill_(mask, 0)
        self.hold_steps.masked_fill_(mask, 0)
        self.wrist_violation.masked_fill_(mask, 0)
        self.attempts.masked_fill_(mask, 0)
        self.phase.masked_fill_(mask, False)
        self.engaged.masked_fill_(mask, False)
        self.success.masked_fill_(mask, False)
        if self.failure_settings.enabled:
            self.failure_elapsed.masked_fill_(mask, 0)
            self.failure_pending.masked_fill_(mask, 0)
            self.failure_reason.masked_fill_(mask, 0)
            self.failure_floor_contact.masked_fill_(mask, 0)
        self.palm_command.copy_(
            torch.where(mask[:, None], self.ctrl[:, self.palm_act], self.palm_command)
        )
        self.finger_command.copy_(
            torch.where(mask[:, None],
                        self.open_pose if self.finger_drive.enabled
                        else self.ctrl[:, self.finger_act], self.finger_command)
        )
        self.finger_velocity.masked_fill_(mask[:, None], 0)
        self.home_rotation.copy_(
            torch.where(mask[:, None, None], self.site_rotation, self.home_rotation)
        )
        self.object_estimate.copy_(
            torch.where(mask[:, None], self.object_position, self.object_estimate)
        )
        offset = self.tensor(self.task["object_in_palm"]).expand(self.worlds, 3).clone()
        if randomized:
            offset += (self.uniform((self.worlds, 3)) * 2 - 1) * self.tensor(
                self.randomization["palm_offset_halfwidth"]
            )
        reach = self.object_estimate - (self.home_rotation @ offset.unsqueeze(-1)).squeeze(-1)
        if arm_reach_mode(self.task) != "initial_estimate":
            self.reach_offset_world.copy_(torch.where(
                mask[:, None], (self.home_rotation @ offset.unsqueeze(-1)).squeeze(-1),
                self.reach_offset_world,
            ))
        lift = self.site_position + self.tensor([0, 0, self.task["lift_height"]])
        goal = lift + (
            self.home_rotation
            @ self.tensor(self.task["object_in_palm"]).expand(self.worlds, 3).unsqueeze(-1)
        ).squeeze(-1)
        for name, value in (("reach_position", reach), ("lift_position", lift), ("goal", goal)):
            current = getattr(self, name)
            current.copy_(torch.where(mask[:, None], value, current))
        if hasattr(self, "recovery_stage"):
            for name in ("stage", "elapsed", "stable", "retries", "contact"):
                getattr(self, "recovery_" + name).masked_fill_(mask, 0)
            self.recovery_engage_allowed.masked_fill_(mask, True)
            self.recovery_anchor.copy_(torch.where(
                mask[:, None], self.object_estimate, self.recovery_anchor))
            self.recovery_target.copy_(torch.where(mask[:, None], reach, self.recovery_target))
        self.rest_height.copy_(torch.where(mask, self.object_position[:, 2], self.rest_height))
        q = self.qpos[:, self.finger_qpos]
        self.history_q.copy_(torch.where(mask[:, None, None], q[:, None, :], self.history_q))
        self.history_error.copy_(
            torch.where(
                mask[:, None, None], (q - self.finger_command)[:, None, :], self.history_error
            )
        )
        return self.observations()

    def _settle_reset(self, mask, accepted_state, table, table_top, settings):
        """Save each world at acceptance; waiting for others must not move it.

        Unselected worlds retain their pre-reset integration state. Selected
        worlds advance under ordinary dynamics until continuously stationary.
        No qpos/qvel clipping, welding, resampling or object exclusion occurs.
        """
        # Python diagnostic hooks may contain host operations which cannot
        # be captured. Keep their historical eager, per-substep execution.
        if (self.capture_reset
                and getattr(self.physics.step, "__func__", None) is WarpPhysics.step):
            from .reset_graph import ResetGraph

            # Settings and diagnostic step hooks may change between resets.
            key = (settings, table, table_top, self.task["physics_dt"], self.physics.step)
            count = int(mask.sum())
            if self.compact_reset and count <= self.worlds // 4:
                from .compact_reset import CompactReset

                if self._compact_reset_key != key:
                    self._compact_resets.clear()
                    self._compact_reset_key = key
                # Fourfold buckets bound allocation/capture costs and padding.
                size = 1
                while size < count:
                    size *= 4
                if size not in self._compact_resets:
                    self._compact_resets[size] = CompactReset(
                        self, size, settings, table, table_top, accepted_state)
                return self._compact_resets[size].run(mask, accepted_state)
            if self._reset_graph_key != key:
                self._reset_graph = ResetGraph(self, settings, table, table_top, accepted_state)
                self._reset_graph_key = key
            return self._reset_graph.run(mask, accepted_state)
        self.last_reset_profile = {"implementation": "eager", "capture_wall_seconds": 0.0}
        dt = self.task["physics_dt"]
        minimum = round(settings.minimum / dt)
        maximum = round(settings.maximum / dt)
        required = max(1, int(np.ceil(settings.hold / dt)))
        remaining = mask.clone()
        consecutive = torch.zeros(self.worlds, dtype=torch.long, device=self.device)
        center = self.tensor(self.reference.model.geom_pos[table, :2])
        halfwidth = self.tensor(self.reference.model.geom_size[table, :2])
        address, dof = self.index.object_qpos, self.index.object_dof
        pose_reference = self.qpos[:, address:address + 7].clone()
        for step in range(maximum):
            self.physics.step()
            velocity = self.qvel[:, dof:dof + 6]
            linear = torch.linalg.vector_norm(velocity[:, :3], dim=-1)
            angular = torch.linalg.vector_norm(velocity[:, 3:], dim=-1)
            position = self.qpos[:, address:address + 3]
            on_table = (
                (position[:, 2] >= table_top)
                & ((position[:, :2] - center).abs() <= halfwidth).all(-1)
            )
            if settings.mode == "pose_window_v1":
                stable = on_table & within_pose_window(
                    self.qpos[:, address:address + 7], pose_reference, settings
                )
                pose_reference.copy_(torch.where(
                    stable[:, None], pose_reference, self.qpos[:, address:address + 7]
                ))
            else:
                stable = (
                    (linear <= settings.linear_speed) & (angular <= settings.angular_speed)
                    & on_table
                )
            consecutive.copy_(torch.where(stable, consecutive + 1, 0))
            newly = remaining & (consecutive >= required) & (step + 1 >= minimum)
            for name, destination in accepted_state.items():
                value = wp.to_torch(getattr(self.physics.data, name))
                condition = newly.reshape((self.worlds,) + (1,) * (value.ndim - 1))
                destination.copy_(torch.where(condition, value, destination))
            # Accepted worlds stop accumulating; failures retain the actual
            # attempted wait instead of the CPU reference/previous reset count.
            self.settling_steps.copy_(torch.where(remaining, step + 1, self.settling_steps))
            self.reset_ready |= newly
            remaining &= ~newly
            # Check completion in small blocks; acceptance is still per substep.
            if (step + 1) % 10 == 0 and not bool(remaining.any()):
                break
        if bool(remaining.any()):
            failed = remaining.nonzero().flatten().cpu().tolist()
            details = [{
                "world": world,
                "object_id": self.bank.variants[int(self.variant_index[world])].object_id,
                "scale": self.bank.variants[int(self.variant_index[world])].scale,
                "linear_m_s": float(linear[world]), "angular_rad_s": float(angular[world]),
            } for world in failed]
            raise ResetNotSettledError(
                f"{len(details)} objects did not settle within {settings.maximum:g}s; "
                f"first failures: {details[:8]}", failures=details,
            )

    def refresh_reach_estimate(self, lifting=None):
        if arm_reach_mode(self.task) == "initial_estimate":
            return
        table = self.reference.model.geom("table").id
        center = self.tensor(self.reference.model.geom_pos[table, :2])
        halfwidth = self.tensor(self.reference.model.geom_size[table, :2])
        top = (self.reference.model.geom_pos[table, 2]
               + self.reference.model.geom_size[table, 2])
        position = self.object_position
        valid = (torch.isfinite(position).all(-1) & (position[:, 2] >= top)
                 & ((position[:, :2] - center).abs() <= halfwidth).all(-1))
        if hasattr(self, "recovery_stage"):
            from .arm_recovery import STATE_NAMES, advance

            state = {name: getattr(self, "recovery_" + name) for name in STATE_NAMES}
            result = advance(
                state, self.site_position, position,
                self.qvel[:, self.index.object_dof:self.index.object_dof + 3],
                self.reach_offset_world, valid, self.phase if lifting is None else lifting,
                self.policy_dt, self.recovery_settings)
            for name, value in result.items():
                getattr(self, "recovery_" + name).copy_(value)
            self.reach_position.copy_(self.recovery_target)
            self.engaged &= self.recovery_engage_allowed
            self.phase &= self.recovery_engage_allowed
        else:
            self.reach_position.copy_(torch.where(
                valid[:, None], position - self.reach_offset_world, self.reach_position))
        self.object_estimate.copy_(torch.where(valid[:, None], position, self.object_estimate))

    def update_failure_end(self):
        if not self.failure_settings.enabled:
            return None
        self.failure_floor_contact.zero_()
        data, model = self.physics.data, self.physics.model
        wp.launch(object_floor_contacts, dim=data.contact.dist.shape[0], inputs=[
            data.nacon, data.contact.worldid, data.contact.dist, data.contact.geom,
            model.geom_bodyid,
            self.reference.model.geom("floor").id, self.index.object_body,
            wp.from_torch(self.failure_floor_contact),
        ], device=self.physics.device)
        found = self.failure_region.classify_torch(
            self.object_position, self.failure_radii[self.variant_index], self.failure_settings,
            self.failure_floor_contact != 0)
        self.failure_elapsed.copy_(torch.where(
            (found != 0) & (self.failure_pending != 0), self.failure_elapsed + self.policy_dt,
            torch.where(found != 0, self.policy_dt, 0.)))
        self.failure_pending.copy_(torch.where(
            found != 0, torch.where(self.failure_pending != 0, self.failure_pending, found), 0))
        accepted = (found != 0) & (
            self.failure_elapsed + 1e-6 >= self.failure_settings.persistence_seconds)
        self.failure_reason.copy_(torch.where(accepted, self.failure_pending, self.failure_reason))
        return self.failure_reason != 0

    def palm_velocity(self, goal):
        position, rotation = self.site_position, self.site_rotation
        cdof, subtree_com, qpos = self.cdof, self.subtree_com, self.qpos
        if self.palm_planner is not None:
            self.palm_planner.update(self)
            position, rotation = self.palm_planner.position, self.palm_planner.rotation
            cdof, subtree_com = self.palm_planner.cdof, self.palm_planner.subtree_com
            qpos = self.palm_planner.qpos
        cdof = cdof[:, self.palm_dofs]
        offset = position - subtree_com[:, self.palm_root]
        linear_jacobian = cdof[..., 3:] + torch.linalg.cross(
            cdof[..., :3], offset[:, None, :].expand_as(cdof[..., :3])
        )
        jacobian = torch.cat((linear_jacobian.transpose(1, 2), cdof[..., :3].transpose(1, 2)), 1)
        linear = bound_norm(3 * (goal - position), 0.15)
        angular = bound_norm(
            3 * rotation_log(self.home_rotation @ rotation.transpose(1, 2)), 0.6
        )
        dt = self.task["physics_dt"]
        lower = torch.maximum(-self.palm_speed, (self.palm_limits[:, 0] - self.palm_command) / dt)
        upper = torch.minimum(self.palm_speed, (self.palm_limits[:, 1] - self.palm_command) / dt)
        if self.palm_command_limits is not None:
            lower = ((self.palm_command_limits[:, 0] - self.palm_command) / dt).clamp(
                -self.palm_speed, self.palm_speed
            )
            upper = ((self.palm_command_limits[:, 1] - self.palm_command) / dt).clamp(
                -self.palm_speed, self.palm_speed
            )
        if self.arm_tracking_limits is not None:
            tracking = (
                qpos[:, self.palm_qpos[:6], None] + self.arm_tracking_limits
                - self.palm_command[:, :6, None]
            ) / dt
            arm_lower, arm_upper = lower[:, :6].clone(), upper[:, :6].clone()
            lower[:, :6] = tracking[..., 0].clamp(arm_lower, arm_upper)
            upper[:, :6] = tracking[..., 1].clamp(arm_lower, arm_upper)
        reference = 0.2 * (self.home - qpos[:, self.palm_qpos])
        return saturated_dls(jacobian, torch.cat((linear, angular), -1), reference, lower, upper)

    def _physics_loop(self):
        dt = self.task["physics_dt"]
        for substep in range(self.task["policy_steps"]):
            self.engaged |= (
                torch.linalg.vector_norm(self.site_position - self.object_estimate, dim=-1)
                < self.task["engage_distance"]
            )
            if hasattr(self, "recovery_stage"):
                self.engaged &= self.recovery_engage_allowed
            candidate = torch.clamp(
                self.palm_command + dt * self.palm_velocity(self.active_goal),
                self.palm_limits[:, 0],
                self.palm_limits[:, 1],
            )
            palm_velocity = (candidate - self.palm_command) / dt
            self.palm_command.copy_(candidate)
            self.finger_command.add_(dt * self.finger_velocity)
            desired = torch.where(self.engaged[:, None], self.active_target, self.open_pose)
            self.finger_velocity.copy_(
                self.task["finger_speed"]
                * self.speed_multiplier[:, None]
                * ((desired - self.finger_command) / self.task["slowdown_distance"]).clamp(-1, 1)
            )
            self.ctrl[:, self.palm_act] = self.palm_command
            servo_count = 8 if self.finger_drive.enabled else 24
            if self.finger_drive.voltage_motor:
                drive = self.finger_drive
                voltage = (drive.position_gain * self.gain_multiplier[:, None]
                           * (self.finger_command - self.qpos[:, self.finger_qpos])
                           / drive.stall_torque + self.finger_velocity / drive.no_load_speed)
                self.ctrl[:, self.finger_act] = voltage.clamp(
                    -drive.voltage_fraction, drive.voltage_fraction
                )
            elif self.finger_motor is not None:
                self.finger_motor.apply(self)
            else:
                self.ctrl[:, self.finger_act] = self.finger_command
            servo_act = self.robot_act[:servo_count]
            servo_qpos = self.robot_qpos[:servo_count]
            servo_dofs = self.robot_dofs[:servo_count]
            gain = self.model_fields["actuator_gainprm"][:, servo_act]
            bias = self.model_fields["actuator_biasprm"][:, servo_act]
            servo = (
                gain[..., 0] * self.ctrl[:, servo_act]
                + bias[..., 0]
                + bias[..., 1] * self.qpos[:, servo_qpos]
                + bias[..., 2] * self.qvel[:, servo_dofs]
            )
            commanded_velocity = torch.cat((palm_velocity, self.finger_velocity), -1)
            commanded_velocity = commanded_velocity[:, :servo_count]
            full = servo - bias[..., 2] * commanded_velocity
            self.applied_force[:, servo_dofs] = full.clamp(
                self.robot_force_low[:servo_count], self.robot_force_high[:servo_count]
            ) - servo.clamp(self.robot_force_low[:servo_count], self.robot_force_high[:servo_count])
            if self.wrist_trace is not None:
                self.wrist_trace.begin(self, palm_velocity)
            self.physics.step()
            if hasattr(self, "recovery_stage"):
                data = self.physics.data
                wp.launch(hand_object_contacts, dim=data.contact.dist.shape[0], inputs=[
                    data.nacon, data.contact.worldid, data.contact.dist, data.contact.geom,
                    self.physics.model.geom_bodyid, wp.from_torch(self.recovery_contact_bodies),
                    self.index.object_body, wp.from_torch(self.recovery_contact),
                ], device=self.physics.device)
            if self.wrist_trace is not None:
                self.wrist_trace.end(self, substep)
            wrist = self.qpos[:, self.palm_qpos[-2:]]
            bounds = self.palm_limits[-2:]
            violation = torch.maximum(bounds[:, 0] - wrist, wrist - bounds[:, 1]).amax(-1)
            self.wrist_violation.copy_(torch.maximum(self.wrist_violation, violation))
            position = self.qpos[:, self.index.object_qpos : self.index.object_qpos + 3]
            near = (
                torch.linalg.vector_norm(position - self.goal, dim=-1) < self.task["goal_tolerance"]
            )
            self.physics_steps.add_(1)
            duration = (
                self.task["evaluation_seconds"] if self.evaluation else self.task["episode_seconds"]
            )
            active = self.physics_steps <= round(duration / dt)
            self.hold_steps.copy_(
                torch.where(active, torch.where(near, self.hold_steps + 1, 0), self.hold_steps)
            )
            self.hold_time.copy_(self.hold_steps * dt)
            self.success |= self.hold_steps >= round(self.task["hold_seconds"] / dt)

    def _capture_physics(self):
        fields = (
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "qacc_warmstart",
            "time",
            "qfrc_applied",
            "xfrc_applied",
            "eq_active",
            "mocap_pos",
            "mocap_quat",
        )
        buffers = (
            "palm_command",
            "finger_command",
            "finger_velocity",
            "engaged",
            "hold_time",
            "success",
            "physics_steps",
            "hold_steps",
            "wrist_violation",
        )
        data = self.physics.data
        saved = {key: wp.to_torch(getattr(data, key)).clone() for key in fields}
        saved_buffers = {key: getattr(self, key).clone() for key in buffers}
        if hasattr(self, "recovery_stage"):
            saved_buffers["recovery_contact"] = self.recovery_contact.clone()
        self._physics_loop()
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        previous_stream = wp.get_stream(self.physics.device)
        try:
            with torch.cuda.graph(graph):
                stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
                wp.set_stream(stream)
                # Register Torch's external capture with Warp's temporary allocator.
                with wp.ScopedCapture(
                    stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL
                ) as capture:
                    self._physics_loop()
        finally:
            wp.set_stream(previous_stream)
        # Warmup and capture must not consume episode time or alter contact history.
        for key, value in saved.items():
            wp.to_torch(getattr(data, key)).copy_(value)
        for key, value in saved_buffers.items():
            getattr(self, key).copy_(value)
        self.physics.mw.forward(self.physics.model, data)
        self.physics_graph = graph
        self.warp_capture = capture.graph

    @torch.no_grad()
    def step(self, action):
        if self.reset_ready is not None and not bool(self.reset_ready.all()):
            raise ResetNotSettledError("Reset has unaccepted worlds; policy step refused")
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action.shape != (self.worlds, 17):
            raise ValueError("Expected [worlds, 17] physical actions")
        if not bool(
            torch.isfinite(action).all() & ((action[:, -1] >= 0) & (action[:, -1] <= 1)).all()
        ):
            raise ValueError("Expected finite physical actions and score in [0,1]")
        duration = (
            self.task["evaluation_seconds"] if self.evaluation else self.task["episode_seconds"]
        )
        if bool((self.physics_steps >= round(duration / self.task["physics_dt"])).any()):
            raise RuntimeError("Episode ended; reset completed worlds before stepping")
        if self.failure_settings.enabled and bool(self.failure_reason.any()):
            raise RuntimeError("Episode failed; reset completed worlds before stepping")
        target = action[:, :16]
        if self.prior:
            projected = (
                target - self.prior_mean
            ) @ self.prior_basis.T @ self.prior_basis + self.prior_mean
            target = (1 - self.prior.beta) * target + self.prior.beta * projected
        target = torch.clamp(target, self.finger_limits[:, 0], self.finger_limits[:, 1])
        previous = self.phase.clone()
        lifting = self.engaged & ((action[:, -1] > self.task["gamma_high"])
                                  | (self.phase & (action[:, -1] >= self.task["gamma_low"])))
        self.refresh_reach_estimate(lifting=lifting)
        self.phase.copy_(
            torch.where(
                self.engaged & (action[:, -1] > self.task["gamma_high"]),
                True,
                torch.where(
                    self.engaged & (action[:, -1] < self.task["gamma_low"]), False, self.phase
                ),
            )
        )
        self.attempts += (~previous & self.phase).long()
        self.active_goal.copy_(
            torch.where(self.phase[:, None], self.lift_position, self.reach_position)
        )
        self.active_target.copy_(target)
        if not self.evaluation:
            disturb = self.uniform((self.worlds,)) < self.randomization["disturbance_probability"]
            impulse = torch.randn((self.worlds, 3), device=self.device, generator=self.generator)
            self.qvel[:, self.index.object_dof : self.index.object_dof + 3] += (
                disturb[:, None] * impulse * self.randomization["disturbance_velocity"]
            )
        self.wrist_violation.zero_()
        if self.capture_physics:
            if self.physics_graph is None:
                self._capture_physics()
            self.physics_graph.replay()
        else:
            self._physics_loop()
        self.physics.mw.forward(self.physics.model, self.physics.data)
        self._check_state_and_capacity()
        self.elapsed.add_(self.policy_dt)
        self.history_q.copy_(torch.roll(self.history_q, -1, dims=1))
        self.history_error.copy_(torch.roll(self.history_error, -1, dims=1))
        self.history_q[:, -1] = self.qpos[:, self.finger_qpos]
        self.history_error[:, -1] = self.qpos[:, self.finger_qpos] - self.finger_command
        observation = self.observations()
        inner = wp.to_torch(self.contacts.inner)
        coverage = (inner * self.link_weights).sum(-1)
        height = (self.object_position[:, 2] - self.rest_height).clamp(0, self.task["height_cap"])
        hold = (
            torch.linalg.vector_norm(self.object_position - self.goal, dim=-1)
            < self.task["goal_tolerance"]
        ).float()
        duration = (
            self.task["evaluation_seconds"] if self.evaluation else self.task["episode_seconds"]
        )
        remaining = round(duration / self.task["physics_dt"]) - (
            self.physics_steps - self.task["policy_steps"]
        )
        reward_dt = remaining.clamp(0, self.task["policy_steps"]) * self.task["physics_dt"]
        reward = reward_dt * (
            self.task["coverage_weight"] * coverage
            + self.task["height_weight"] * height
            + self.task["hold_weight"] * hold
        )
        duration = (
            self.task["evaluation_seconds"] if self.evaluation else self.task["episode_seconds"]
        )
        truncated = self.elapsed >= duration - 1e-5
        info = {
            "success": self.success.clone(),
            "attempts": self.attempts.clone(),
            "phase": self.phase.clone(),
            "engaged": self.engaged.clone(),
            "coverage": coverage,
            "height": height,
            "hold": hold,
            "variant": self.variant_index.clone(),
            "wrist_limit_violation_rad": self.wrist_violation.clone(),
        }
        if hasattr(self, "recovery_stage"):
            info["arm_recovery_stage"] = self.recovery_stage.clone()
            info["arm_recovery_retries"] = self.recovery_retries.clone()
        terminated = self.update_failure_end()
        if terminated is None:
            terminated = torch.zeros_like(truncated)
        else:
            info["failure_reason"] = self.failure_reason.clone()
            truncated &= ~terminated
        return observation, reward, terminated, truncated, info

    def _check_state_and_capacity(self):
        data = self.physics.data
        if int(wp.to_torch(data.nacon)[0]) > data.contact.dist.shape[0]:
            raise RuntimeError("Warp contact capacity exceeded; increase contacts_per_world")
        if bool((wp.to_torch(data.nefc) > data.njmax).any()):
            raise RuntimeError("Warp constraint capacity exceeded; increase constraints_per_world")
        if not bool(torch.isfinite(self.qpos).all() & torch.isfinite(self.qvel).all()):
            raise FloatingPointError("Non-finite Warp task state")

        tolerance = self.bank.metadata["wrist_constraints"]["violation_tolerance_rad"]
        if bool((self.wrist_violation > tolerance).any()):
            degrees = float(torch.rad2deg(self.wrist_violation.max()))
            raise FloatingPointError(
                f"Actual Boya wrist angle exceeds hardware description bounds: "
                f"{degrees:.3f} deg overrun during policy step"
            )

    @torch.no_grad()
    def observations(self):
        contacts, _ = self.contacts.update()
        relative = (
            self.site_rotation.transpose(1, 2)
            @ (self.object_position - self.site_position).unsqueeze(-1)
        ).squeeze(-1)
        teacher = torch.cat((contacts, relative, self.qpos[:, self.finger_qpos]), -1)
        critic = torch.cat(
            (
                teacher,
                self.object_position,
                self.qvel[:, self.index.object_dof : self.index.object_dof + 3],
            ),
            -1,
        )
        student = torch.cat((self.history_q.flatten(1), self.history_error.flatten(1)), -1)
        return {"student": student, "teacher": teacher, "critic": critic}

    def snapshot(self, world=0):
        """Explicit host readback for diagnostics/rendering, never for policy input."""
        wp.synchronize_device(self.physics.device)
        model = copy.copy(self.reference.model)
        for name, values in self.model_fields.items():
            target = getattr(model, name)
            target[:] = values[world].cpu().numpy().reshape(target.shape)
        if self.bank.proxies:
            self.bank.proxies.apply_cpu(model, int(self.variant_index[world]))
        data = mujoco.MjData(model)
        self.physics.mw.get_data_into(data, model, self.physics.data, world_id=world)
        mujoco.mj_forward(model, data)
        return model, data
