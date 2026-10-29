"""Prepare fresh strict resets in batches and consume each initial state once.

All physics, randomization and acceptance run through ordinary WarpTask.reset.
The buffer changes when independent episode draws are prepared, not their task
or distribution. It never reuses a consumed sample or parks a terminated episode
inside the PPO rollout. A separate random stream is seeded from the task RNG at
refill; fixed-seed trajectories therefore differ from immediate reset sampling.
"""

import time
import weakref

import torch
import warp as wp

INTEGRATION_FIELDS = (
    "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time", "qfrc_applied",
    "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat",
)
RESET_FIELDS = (
    "support_pose_index", "support_pose_rejections",
    "elapsed", "hold_time", "physics_steps", "hold_steps", "wrist_violation", "attempts",
    "phase", "engaged", "success", "variant_index", "mass_multiplier", "gain_multiplier",
    "speed_multiplier", "history_q", "history_error", "home_rotation", "reach_position",
    "lift_position", "object_estimate", "goal", "rest_height", "reset_ready", "settling_steps",
    "palm_command", "finger_command", "finger_velocity", "reach_offset_world",
    "failure_elapsed", "failure_pending", "failure_reason", "failure_floor_contact",
    "recovery_stage", "recovery_anchor", "recovery_target", "recovery_elapsed",
    "recovery_stable", "recovery_retries", "recovery_contact", "recovery_engage_allowed",
)


class PreparedReset:
    def __init__(self, env, worlds):
        from .warp_task import WarpTask

        if worlds < env.worlds:
            raise ValueError("Prepared reset buffer must hold at least one complete task batch")
        self.env = weakref.proxy(env)
        self.source = WarpTask(
            env.bank, worlds=worlds, device=str(env.device), evaluation=False,
            capture_physics=False, capture_reset=env.capture_reset, compact_reset=False,
            prepared_reset_worlds=0,
        )
        workspace = getattr(env.physics.data, "_boya_ccd_scratch", None)
        if workspace is not None and worlds == env.worlds:
            # Refill pauses collection. Both graphs replay on the current Torch
            # stream; capture setup synchronizes before using another stream.
            # No simultaneous physics or contact state lives in this workspace.
            self.source.physics.data._boya_ccd_scratch = workspace
        self.worlds = worlds
        env.prepared_reset_cursor = torch.tensor(worlds, dtype=torch.long, device=env.device)

    def _refill(self):
        env, source = self.env, self.source
        seed = int(torch.randint(2**63 - 1, (), device=env.device, generator=env.generator))
        source.generator.manual_seed(seed)
        source.reset()
        source._check_state_and_capacity()
        # Only the explicit pose-pool mode can retry orientations of the same draw.
        # Exhausted retries raise; no object or domain-parameter draw is discarded.
        if source.reset_ready is not None and not bool(source.reset_ready.all()):
            raise RuntimeError("Prepared reset contains an unaccepted initial state")
        env.prepared_reset_cursor.zero_()
        return {"seed": seed, **(source.last_reset_profile or {"implementation": "fixed"})}

    def run(self, mask):
        env, source = self.env, self.source
        selected = mask.nonzero().flatten()
        if env.reset_ready is not None:
            env.reset_ready.masked_fill_(mask, False)
        started = time.monotonic()
        fills, offset = [], 0
        completed = False
        try:
            while offset < selected.numel():
                cursor = int(env.prepared_reset_cursor)
                if cursor == self.worlds:
                    fills.append(self._refill())
                    cursor = 0
                count = min(selected.numel() - offset, self.worlds - cursor)
                rows = selected[offset:offset + count]
                for name in INTEGRATION_FIELDS:
                    wp.to_torch(getattr(env.physics.data, name))[rows] = wp.to_torch(
                        getattr(source.physics.data, name))[cursor:cursor + count]
                for name, value in env.model_fields.items():
                    value[rows] = source.model_fields[name][cursor:cursor + count]
                for name in RESET_FIELDS:
                    value = getattr(env, name, None)
                    if value is not None:
                        value[rows] = getattr(source, name)[cursor:cursor + count]
                env.prepared_reset_cursor.add_(count)
                offset += count
            env.physics.mw.forward(env.physics.model, env.physics.data)
            observation = env.observations()
            completed = True
            return observation
        finally:
            if not completed and env.reset_ready is not None:
                env.reset_ready.masked_fill_(mask, False)
            env.last_reset_profile = {
                "implementation": "prepared_reset_v1", "selected_worlds": selected.numel(),
                "buffer_worlds": self.worlds, "buffer_samples_consumed": offset,
                "buffer_remaining": self.worlds - int(env.prepared_reset_cursor),
                "refills": len(fills), "refill_profiles": fills,
                "capture_wall_seconds": sum(row.get("capture_wall_seconds", 0.) for row in fills),
                "reset_wall_seconds": time.monotonic() - started,
                "acceptance_check_interval": 1,
                "samples_reused": 0,
            }
