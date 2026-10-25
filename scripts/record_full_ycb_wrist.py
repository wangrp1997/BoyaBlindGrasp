"""Repeat the full-scale protocol and retain measured motion for peak videos.

This wraps train_full_ycb without changing its policy, controller or physics.
Install the observer before graph capture. Rendering uses recorded qpos rather
than another dynamics rollout, which could diverge at contacts on the GPU.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import train_full_ycb as training

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, WristTrace


class MotionTrace(WristTrace):
    def __init__(self, env):
        super().__init__(env)
        shape = (env.task["policy_steps"], env.worlds)
        self.motion_qpos = torch.empty((*shape, env.qpos.shape[1]), device=env.device)
        self.motion_qvel = torch.empty((*shape, env.qvel.shape[1]), device=env.device)
        self.motion_command = torch.empty((*shape, 8), device=env.device)
        self.motion_engaged = torch.empty(shape, device=env.device, dtype=torch.bool)

    def end(self, env, substep):
        super().end(env, substep)
        self.motion_qpos[substep].copy_(env.qpos)
        self.motion_qvel[substep].copy_(env.qvel)
        self.motion_command[substep].copy_(env.palm_command)
        self.motion_engaged[substep].copy_(env.engaged)


class Recording:
    def __init__(self, env, output, search_steps):
        self.env, self.output, self.search_steps = env, output, search_steps
        self.trace = MotionTrace(env)
        self.initial_qpos = env.qpos.cpu().numpy().copy()
        self.chunks = []
        self.peak = None
        self.wrist_violation = 0.0

    def enable(self):
        env = self.env
        env.wrist_trace = self.trace
        env.physics_graph = None
        if env.capture_physics:
            saved = TaskSnapshot.capture(env)
            env._capture_physics()
            saved.restore(env)
            self.trace.jacobian_nnz_excess.zero_()
        step = env.step

        @torch.no_grad()
        def recorded_step(action):
            elapsed = env.elapsed.cpu().numpy().copy()
            result = step(action)
            chunk = {
                "qpos": self.trace.motion_qpos.cpu().numpy(),
                "qvel": self.trace.motion_qvel.cpu().numpy(),
                "palm_command": self.trace.motion_command.cpu().numpy(),
                "engaged": self.trace.motion_engaged.cpu().numpy(),
                "wrist": self.trace.values.cpu().numpy(),
                "mimic_error": self.trace.mimic_error.cpu().numpy(),
                "goal": env.active_goal.cpu().numpy().copy(),
                "phase": env.phase.cpu().numpy().copy(),
                "variant": env.variant_index.cpu().numpy().copy(),
                "action": action.cpu().numpy().copy(),
                "elapsed_before": elapsed,
            }
            # Every .cpu() above owns a separate allocation; the graph buffers
            # remain fixed and can safely be overwritten by the next step.
            self.chunks.append(chunk)
            self.wrist_violation = max(self.wrist_violation, float(env.wrist_violation.max()))
            speed = np.abs(chunk["wrist"][..., self.trace.names.index("velocity_after")])
            index = np.unravel_index(np.argmax(speed), speed.shape)
            substep, world, axis = (int(value) for value in index)
            value = float(speed[index])
            policy_step = len(self.chunks) - 1
            if policy_step < self.search_steps and (
                self.peak is None or value > self.peak["speed_rad_s"]
            ):
                variant = env.bank.variants[int(chunk["variant"][world])]
                self.peak = {
                    "speed_rad_s": value,
                    "signed_velocity_rad_s": float(chunk["wrist"][index][
                        self.trace.names.index("velocity_after")
                    ]),
                    "policy_step_zero_based": policy_step,
                    "physics_substep_zero_based": substep,
                    "world": world,
                    "axis": axis,
                    "joint": ("FAJ3", "FAJ1")[axis],
                    "object_id": variant.object_id,
                    "scale": variant.scale,
                    "variant": int(chunk["variant"][world]),
                    "time_s": float(elapsed[world] + (substep + 1) * env.task["physics_dt"]),
                    "phase": "lift" if chunk["phase"][world] else "reach",
                    "score": float(chunk["action"][world, -1]),
                    "engaged": bool(chunk["engaged"][substep, world]),
                }
                training.write_json(self.output / "peak_so_far.json", self.peak)
                print(json.dumps({"video_capture_peak": self.peak}), flush=True)
            return result

        env.step = recorded_step
        return self.trace

    def export(self):
        if self.peak is None:
            return
        world = self.peak["world"]
        substeps = self.env.task["policy_steps"]
        dt = self.env.task["physics_dt"]
        selected = {}
        for key in ("qpos", "qvel", "palm_command", "engaged", "wrist", "mimic_error"):
            selected[key] = np.concatenate([chunk[key][:, world] for chunk in self.chunks])
        for key in ("goal", "phase", "variant", "action"):
            selected[key] = np.repeat(
                np.stack([chunk[key][world] for chunk in self.chunks]), substeps, axis=0
            )
        selected["time"] = np.concatenate([
            chunk["elapsed_before"][world] + (np.arange(substeps) + 1) * dt
            for chunk in self.chunks
        ])
        selected["names"] = np.array(self.trace.names)
        selected["initial_qpos"] = self.initial_qpos[world]
        path = self.output / "peak_world_motion.npz"
        np.savez_compressed(path, **selected)
        peak_index = self.peak["policy_step_zero_based"] * substeps + self.peak[
            "physics_substep_zero_based"
        ]
        # Check alignment independently of the argmax metadata.
        actual = abs(selected["qvel"][peak_index, int(self.env.palm_dofs[-2 + self.peak["axis"]])])
        if actual != self.peak["speed_rad_s"]:
            raise AssertionError("Saved qvel does not match measured peak")
        report = {
            "kind": "new_full_scale_capture_not_original_21p3856_event",
            "original_run": "runs/palm_command_margin_full_ycb_4096_20261023_131956",
            "original_peak_rad_s": 21.385616302490234,
            "original_event_has_video": False,
            "worlds": self.env.worlds,
            "variants": len(self.env.bank.variants),
            "search_policy_steps": self.search_steps,
            "recorded_policy_steps": len(self.chunks),
            "physics_dt": dt,
            "peak": self.peak,
            "peak_frame_index": peak_index,
            "max_wrist_overrun_deg": float(np.rad2deg(self.wrist_violation)),
            "motion_sha256": sha256(path),
            "script_sha256": sha256(Path(__file__)),
            "render_method": "saved measured qpos; no dynamics resimulation",
            "policy_status": "unconverged PPO exploration; not a grasp success demo",
        }
        training.write_json(self.output / "capture_report.json", report)
        print(json.dumps({"video_capture_saved": report}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--peak-search-policy-steps", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    if args.peak_search_policy_steps < 1:
        parser.error("Positive peak search duration required")
    recording = None

    def enable(env):
        nonlocal recording
        recording = Recording(env, args.output, args.peak_search_policy_steps)
        return recording.enable()

    training.enable_wrist_trace = enable
    sys.argv = [sys.argv[0], *remaining, "--output", str(args.output)]
    if "--trace-wrist" not in sys.argv:
        sys.argv.append("--trace-wrist")
    try:
        training.main()
    finally:
        if recording is not None:
            recording.export()


if __name__ == "__main__":
    main()
