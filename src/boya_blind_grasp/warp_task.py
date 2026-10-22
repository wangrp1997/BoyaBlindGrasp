"""Batched device task and eight-axis palm control on MuJoCo Warp + Torch CUDA.

All policy-time state, randomization, contact masks, reward, history and reset
remain on device. CPU snapshots are explicit diagnostics, outside the rollout.
"""

import copy

import mujoco
import numpy as np
import torch
import warp as wp

from .device_contacts import DeviceContacts
from .robot import HOME
from .task import BODY_FIELDS, GEOM_FIELDS, PaperTaskEnv
from .tensor_math import bound_norm, euler_xyz_quat, quat_to_matrix, rotation_log, saturated_dls
from .warp_backend import WarpPhysics


class WarpTask:
    def __init__(
        self, bank, worlds=8, *, device="cuda:0", seed=0, evaluation=False, capture_physics=True
    ):
        if worlds < 1:
            raise ValueError("Positive number of worlds required")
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
        self.physics = WarpPhysics(
            self.reference.model,
            self.reference.data,
            worlds,
            device,
            batch_sizes={field: worlds for field in fields},
            contacts_per_world=self.config["simulation"]["contacts_per_world"],
            constraints_per_world=self.config["simulation"]["constraints_per_world"],
        )
        # Use one CUDA stream for Warp kernels and zero-copy Torch tensor views.
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))
        self.contacts = DeviceContacts(self.physics, self.reference.surfaces, self.index)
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
        self.variant_body = {
            name: self.tensor(np.stack([v.body[name] for v in bank.variants]))
            for name in BODY_FIELDS
        }
        self.variant_inverse = self.tensor(np.stack([v.dof_invweight for v in bank.variants]))
        self.variant_mesh = self.tensor([v.mesh_id for v in bank.variants], dtype=torch.int32)
        self.variant_material = self.tensor(
            [v.material_id for v in bank.variants], dtype=torch.int32
        )
        vertex_count = max(len(v.vertices) for v in bank.variants)
        padded = np.zeros((len(bank.variants), vertex_count, 3), dtype=np.float32)
        self.vertex_valid = torch.zeros(
            (len(bank.variants), vertex_count), dtype=torch.bool, device=self.device
        )
        for i, variant in enumerate(bank.variants):
            padded[i, : len(variant.vertices)] = variant.vertices
            self.vertex_valid[i, : len(variant.vertices)] = True
        self.vertices = self.tensor(padded)
        self.initial_qpos = self.tensor(self.reference.data.qpos)
        self.initial_ctrl = self.tensor(self.reference.data.ctrl)
        # Start reset settling from the named home/open pose, not a previous episode.
        self.initial_qpos[self.palm_qpos] = self.home
        self.initial_qpos[self.finger_qpos] = self.tensor(self.reference.open_pose)
        self.open_pose = self.tensor(self.reference.open_pose)
        self.palm_command = self.ctrl[:, self.palm_act].clone()
        self.finger_command = self.ctrl[:, self.finger_act].clone()
        self.finger_velocity = torch.zeros_like(self.finger_command)
        self.active_target = self.finger_command.clone()
        self.active_goal = self.tensor(self.reference.reach_position).expand(worlds, 3).clone()
        self.capture_physics, self.physics_graph = capture_physics, None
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
        self.goal = self.tensor(self.reference.goal).expand(worlds, 3).clone()
        self.rest_height = torch.full((worlds,), self.reference.rest_height, device=self.device)
        self.prior = self.reference.prior
        if self.prior:
            self.prior_mean, self.prior_basis = (
                self.tensor(self.prior.mean),
                self.tensor(self.prior.basis),
            )
        self.history_q[:] = self.qpos[:, self.finger_qpos].unsqueeze(1)
        self.history_error[:] = (self.qpos[:, self.finger_qpos] - self.finger_command).unsqueeze(1)

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=self.device)

    @property
    def policy_dt(self):
        return self.task["physics_dt"] * self.task["policy_steps"]

    def uniform(self, shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _assign(self, name, index, values, mask):
        destination = self.model_fields[name][:, index]
        values = values.reshape(destination.shape)
        condition = mask.reshape((self.worlds,) + (1,) * (destination.ndim - 1))
        destination.copy_(torch.where(condition, values, destination))

    @torch.no_grad()
    def reset(self, mask=None, *, randomize=True, variant=None):
        mask = (
            torch.ones(self.worlds, dtype=torch.bool, device=self.device)
            if mask is None
            else torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        )
        if mask.shape != (self.worlds,):
            raise ValueError("Reset mask must have one entry per world")
        if not bool(mask.any()):
            return self.observations()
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
        for geom in self.bank.object_geoms:
            for name, values in self.variant_geom.items():
                self._assign(name, geom, values[choices], mask)
            self._assign("geom_dataid", geom, self.variant_mesh[choices], mask)
            self._assign("geom_matid", geom, self.variant_material[choices], mask)
        for name in ("actuator_gainprm", "actuator_biasprm"):
            values = self.model_defaults[name][self.finger_act].unsqueeze(0)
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
        quat = euler_xyz_quat(euler)
        rotation = quat_to_matrix(quat)
        vertex_z = (self.vertices[choices] * rotation[:, None, 2, :]).sum(-1)
        bottom = vertex_z.masked_fill(~self.vertex_valid[choices], torch.inf).min(-1).values
        table = self.reference.model.geom("table").id
        table_top = (
            self.reference.model.geom_pos[table, 2] + self.reference.model.geom_size[table, 2]
        )
        position = torch.cat((xy, (table_top - bottom + 0.001)[:, None]), -1)
        address = self.index.object_qpos
        self.qpos[:, address : address + 7] = torch.where(
            mask[:, None], torch.cat((position, quat), -1), self.qpos[:, address : address + 7]
        )
        self.physics.mw.forward(self.physics.model, d)
        for _ in range(round(self.task["settle_seconds"] / self.task["physics_dt"])):
            self.physics.step()
        for name, before in preserved.items():
            value = wp.to_torch(getattr(d, name))
            condition = mask.reshape((self.worlds,) + (1,) * (value.ndim - 1))
            value.copy_(torch.where(condition, value, before))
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
        self.palm_command.copy_(
            torch.where(mask[:, None], self.ctrl[:, self.palm_act], self.palm_command)
        )
        self.finger_command.copy_(
            torch.where(mask[:, None], self.ctrl[:, self.finger_act], self.finger_command)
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
        lift = self.site_position + self.tensor([0, 0, self.task["lift_height"]])
        goal = lift + (
            self.home_rotation
            @ self.tensor(self.task["object_in_palm"]).expand(self.worlds, 3).unsqueeze(-1)
        ).squeeze(-1)
        for name, value in (("reach_position", reach), ("lift_position", lift), ("goal", goal)):
            current = getattr(self, name)
            current.copy_(torch.where(mask[:, None], value, current))
        self.rest_height.copy_(torch.where(mask, self.object_position[:, 2], self.rest_height))
        q = self.qpos[:, self.finger_qpos]
        self.history_q.copy_(torch.where(mask[:, None, None], q[:, None, :], self.history_q))
        self.history_error.copy_(
            torch.where(
                mask[:, None, None], (q - self.finger_command)[:, None, :], self.history_error
            )
        )
        return self.observations()

    def palm_velocity(self, goal):
        cdof = self.cdof[:, self.palm_dofs]
        offset = self.site_position - self.subtree_com[:, self.palm_root]
        linear_jacobian = cdof[..., 3:] + torch.linalg.cross(
            cdof[..., :3], offset[:, None, :].expand_as(cdof[..., :3])
        )
        jacobian = torch.cat((linear_jacobian.transpose(1, 2), cdof[..., :3].transpose(1, 2)), 1)
        linear = bound_norm(3 * (goal - self.site_position), 0.15)
        angular = bound_norm(
            3 * rotation_log(self.home_rotation @ self.site_rotation.transpose(1, 2)), 0.6
        )
        dt = self.task["physics_dt"]
        lower = torch.maximum(-self.palm_speed, (self.palm_limits[:, 0] - self.palm_command) / dt)
        upper = torch.minimum(self.palm_speed, (self.palm_limits[:, 1] - self.palm_command) / dt)
        reference = 0.2 * (self.home - self.qpos[:, self.palm_qpos])
        return saturated_dls(jacobian, torch.cat((linear, angular), -1), reference, lower, upper)

    def _physics_loop(self):
        dt = self.task["physics_dt"]
        for substep in range(self.task["policy_steps"]):
            self.engaged |= (
                torch.linalg.vector_norm(self.site_position - self.object_estimate, dim=-1)
                < self.task["engage_distance"]
            )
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
            self.ctrl[:, self.finger_act] = self.finger_command
            gain = self.model_fields["actuator_gainprm"][:, self.robot_act]
            bias = self.model_fields["actuator_biasprm"][:, self.robot_act]
            servo = (
                gain[..., 0] * self.ctrl[:, self.robot_act]
                + bias[..., 0]
                + bias[..., 1] * self.qpos[:, self.robot_qpos]
                + bias[..., 2] * self.qvel[:, self.robot_dofs]
            )
            commanded_velocity = torch.cat((palm_velocity, self.finger_velocity), -1)
            full = servo - bias[..., 2] * commanded_velocity
            self.applied_force[:, self.robot_dofs] = full.clamp(
                self.robot_force_low, self.robot_force_high
            ) - servo.clamp(self.robot_force_low, self.robot_force_high)
            if self.wrist_trace is not None:
                self.wrist_trace.begin(self, palm_velocity)
            self.physics.step()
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
        target = action[:, :16]
        if self.prior:
            projected = (
                target - self.prior_mean
            ) @ self.prior_basis.T @ self.prior_basis + self.prior_mean
            target = (1 - self.prior.beta) * target + self.prior.beta * projected
        target = torch.clamp(target, self.finger_limits[:, 0], self.finger_limits[:, 1])
        previous = self.phase.clone()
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
        return observation, reward, torch.zeros_like(truncated), truncated, info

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
        data = mujoco.MjData(model)
        self.physics.mw.get_data_into(data, model, self.physics.data, world_id=world)
        mujoco.mj_forward(model, data)
        return model, data
