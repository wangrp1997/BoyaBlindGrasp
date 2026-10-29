"""Batched GPU physics bootstrap; task logic is not yet implemented on device."""

import os
import time

import mujoco
import numpy as np

from .env import BlindGraspEnv
from .robot import MIMIC_JOINTS, repository_root


class WarpPhysics:
    def __init__(
        self,
        model,
        data,
        worlds=8,
        device="cuda:0",
        batch_sizes=None,
        contacts_per_world=128,
        constraints_per_world=512,
        collision_kernel="legacy",
    ):
        import mujoco_warp as mw
        import warp as wp

        from .warp_collision import configure_collision_kernels

        if worlds < 1:
            raise ValueError("Positive world count required")
        configure_collision_kernels(collision_kernel)
        if os.environ.get("BOYA_COLLISION_SCRATCH") == "1":
            from .collision_scratch import install_collision_scratch

            install_collision_scratch()
        self.wp, self.mw = wp, mw
        cache = repository_root() / "runs/warp_cache"
        cache.mkdir(parents=True, exist_ok=True)
        wp.config.kernel_cache_dir = str(cache)
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("CUDA unavailable; use the CPU reference environment")
        self.device, self.worlds, self.cpu_model = device, worlds, model
        with wp.ScopedDevice(device):
            self.model = mw.put_model(model, batch_sizes=batch_sizes)
            self.data = mw.put_data(
                model, data, nworld=worlds, nconmax=contacts_per_world, njmax=constraints_per_world
            )
            if os.environ.get("BOYA_COLLISION_SCRATCH") == "1":
                # Owned by the batch; an equal-size, sequential prepared-reset
                # source may explicitly share this workspace before any capture.
                self.data._boya_ccd_scratch = {}

    def set_control(self, control):
        control = np.asarray(control, dtype=np.float32)
        if control.shape != (self.worlds, self.cpu_model.nu) or not np.all(np.isfinite(control)):
            raise ValueError("Expected finite [worlds, actuators] controls")
        with self.wp.ScopedDevice(self.device):
            self.wp.copy(self.data.ctrl, self.wp.array(control, dtype=self.wp.float32))

    def step(self):
        with self.wp.ScopedDevice(self.device):
            self.mw.step(self.model, self.data)

    def copy_world(self, world=0):
        result = mujoco.MjData(self.cpu_model)
        self.mw.get_data_into(result, self.cpu_model, self.data, world_id=world)
        return result


def smoke(worlds=8, steps=100):
    if worlds < 1 or steps < 1:
        raise ValueError("Positive worlds and steps required")
    env = BlindGraspEnv()
    physics = WarpPhysics(env.model, env.data, worlds)
    controls = np.tile(env.data.ctrl, (worlds, 1))
    # Distinct worlds exercise independent controls, including mimic responses.
    controls[:, env.index.finger_act] += np.linspace(0, 0.08, worlds)[:, None]
    physics.set_control(controls)
    started = time.perf_counter()
    for _ in range(steps):
        physics.step()
    physics.wp.synchronize()
    seconds = time.perf_counter() - started
    states = [physics.copy_world(i) for i in range(worlds)]
    if not all(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) for d in states):
        raise FloatingPointError("Non-finite Warp state")
    # CPU reference for the last world, which receives the largest closure target.
    reference = mujoco.MjData(env.model)
    reference.qpos[:] = env.data.qpos
    reference.qvel[:] = env.data.qvel
    reference.ctrl[:] = controls[-1]
    mujoco.mj_forward(env.model, reference)
    for _ in range(steps):
        mujoco.mj_step(env.model, reference)
    mimic_error = max(
        abs(float(d.qpos[env.model.joint(c).qposadr[0]] - d.qpos[env.model.joint(p).qposadr[0]]))
        for d in states
        for c, p in MIMIC_JOINTS
    )
    return {
        "kind": "batched_physics_smoke",
        "device": physics.device,
        "worlds": worlds,
        "steps_per_world": steps,
        "finite": True,
        "physics_dt": env.config.physics_dt,
        "wall_seconds_including_first_kernel_compilation": seconds,
        "max_mimic_error_rad": mimic_error,
        "max_qpos_difference_from_cpu_last_world": float(
            np.max(np.abs(states[-1].qpos - reference.qpos))
        ),
        "scope": "GPU physics only; no vectorized policy/task training loop yet",
    }
