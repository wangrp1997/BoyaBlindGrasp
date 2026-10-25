"""Record selected worlds during actual recurrent PPO, without scripted actions.

The observer copies measured states after each physical step. Rendering is a
separate operation; no object poses or physical parameters are changed here.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import train_full_ycb as training

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.reward_audit import BoundaryRewardAudit
from boya_blind_grasp.robot import MIMIC_JOINTS, repository_root


class MotionObserver:
    def __init__(self, env, worlds):
        self.worlds = torch.tensor(worlds, dtype=torch.long, device=env.device)
        shape = (env.task["policy_steps"], len(worlds))
        self.qpos = torch.empty((*shape, env.qpos.shape[1]), device=env.device)
        self.qvel = torch.empty((*shape, env.qvel.shape[1]), device=env.device)
        self.engaged = torch.empty(shape, device=env.device, dtype=torch.bool)
        self.object_velocity_before = torch.empty((*shape, 3), device=env.device)
        self.before_object_velocity = torch.empty((len(worlds), 3), device=env.device)
        self.wrist_speed = torch.empty((shape[0], env.worlds, 2), device=env.device)
        self.mimic = torch.empty((shape[0], env.worlds), device=env.device)
        self.pairs = [(int(env.reference.model.joint(child).qposadr[0]),
                       int(env.reference.model.joint(parent).qposadr[0]))
                      for child, parent in MIMIC_JOINTS]

    def begin(self, env, velocity):
        address = env.index.object_dof
        self.before_object_velocity.copy_(env.qvel[self.worlds, address:address + 3])

    def end(self, env, substep):
        self.qpos[substep].copy_(env.qpos[self.worlds])
        self.qvel[substep].copy_(env.qvel[self.worlds])
        self.engaged[substep].copy_(env.engaged[self.worlds])
        self.object_velocity_before[substep].copy_(self.before_object_velocity)
        self.wrist_speed[substep].copy_(env.qvel[:, env.palm_dofs[-2:]])
        mimic = torch.zeros(env.worlds, device=env.device)
        for child, parent in self.pairs:
            mimic = torch.maximum(mimic, (env.qpos[:, child] - env.qpos[:, parent]).abs())
        self.mimic[substep].copy_(mimic)


class Recording:
    def __init__(self, trainer, output, objects, policy_steps, audit_reward_contacts=False):
        self.trainer, self.env, self.output = trainer, trainer.env, output
        self.policy_steps = policy_steps
        env = self.env
        if policy_steps > int(np.ceil(env.task["episode_seconds"] / env.policy_dt)):
            raise ValueError("Record at most the first episode; later resets may change objects")
        choices = env.variant_index.cpu().tolist()
        self.selected = []
        for object_id in objects:
            candidates = [world for world, choice in enumerate(choices)
                          if env.bank.variants[choice].object_id == object_id
                          and env.bank.variants[choice].scale == 1.0]
            if not candidates:
                raise ValueError(f"No scale-1 world for demo object {object_id}")
            world = candidates[0]
            self.selected.append({"world": world, "object_id": object_id, "scale": 1.0,
                                  "variant": choices[world]})
        self.worlds = [row["world"] for row in self.selected]
        self.trace = MotionObserver(env, self.worlds)
        self.initial_qpos = env.qpos[self.trace.worlds].cpu().numpy().copy()
        self.initial_qvel = env.qvel[self.trace.worlds].cpu().numpy().copy()
        self.initial_goal = env.goal[self.trace.worlds].cpu().numpy().copy()
        self.initial_rest_height = env.rest_height[self.trace.worlds].cpu().numpy().copy()
        self.mass_multiplier = env.mass_multiplier[self.trace.worlds].cpu().numpy().copy()
        self.chunks, self.diagnostics = [], []
        self.failed = None
        self.reward_audit = BoundaryRewardAudit(env) if audit_reward_contacts else None

    def enable(self):
        env = self.env
        env.wrist_trace = self.trace
        env.physics_graph = None
        if env.capture_physics:
            saved = TaskSnapshot.capture(env)
            env._capture_physics()
            saved.restore(env)
        original_step = env.step

        @torch.no_grad()
        def recorded_step(action):
            steps_before = env.physics_steps.clone()
            elapsed = env.elapsed[self.trace.worlds].cpu().numpy().copy()
            choices = env.variant_index[self.trace.worlds].cpu().numpy().copy()
            address = env.index.object_dof
            object_velocity = env.qvel[self.trace.worlds, address:address + 3].cpu().numpy().copy()
            result, failure = None, None
            try:
                result = original_step(action)
                if self.reward_audit is not None:
                    self.reward_audit.capture(result)
            except BaseException as error:
                failure = repr(error)
                self.failed = failure
            advanced = bool((env.physics_steps - steps_before == env.task["policy_steps"]).all())
            if advanced:
                diagnostic = {
                    "policy_step": len(self.diagnostics),
                    "completed_PPO_updates": self.trainer.progress.iterations,
                    "wrist_speed_max_rad_s": float(self.trace.wrist_speed.abs().max()),
                    "mimic_error_max_rad": float(self.trace.mimic.max()),
                    "wrist_overrun_max_deg": float(torch.rad2deg(env.wrist_violation.max())),
                    "rejected_step": failure,
                }
                self.diagnostics.append(diagnostic)
                if len(self.chunks) < self.policy_steps:
                    chunk = {
                        "qpos": self.trace.qpos.cpu().numpy().copy(),
                        "qvel": self.trace.qvel.cpu().numpy().copy(),
                        "engaged": self.trace.engaged.cpu().numpy().copy(),
                        "goal": env.active_goal[self.trace.worlds].cpu().numpy().copy(),
                        "phase": env.phase[self.trace.worlds].cpu().numpy().copy(),
                        "variant": choices,
                        "action": action[self.trace.worlds].detach().cpu().numpy().copy(),
                        "success": env.success[self.trace.worlds].cpu().numpy().copy(),
                        "disturbance_delta_v": (
                            self.trace.object_velocity_before[0].cpu().numpy() - object_velocity
                        ),
                        "elapsed_before": elapsed,
                        "completed_updates": self.trainer.progress.iterations,
                        "rejected": failure is not None,
                    }
                    self.chunks.append(chunk)
            if failure is not None:
                raise RuntimeError(f"Recorded training step failed: {failure}")
            return result

        env.step = recorded_step
        print(json.dumps({"demo_worlds": self.selected}), flush=True)

    def export(self):
        env, dt = self.env, self.env.task["physics_dt"]
        self.output.mkdir(parents=True, exist_ok=True)
        if self.reward_audit is not None:
            self.reward_audit.export(self.output)
        for selected_index, row in enumerate(self.selected):
            arrays = {"initial_qpos": self.initial_qpos[selected_index],
                      "initial_qvel": self.initial_qvel[selected_index],
                      "initial_goal": self.initial_goal[selected_index],
                      "rest_height": self.initial_rest_height[selected_index],
                      "mass_multiplier": self.mass_multiplier[selected_index]}
            if not self.chunks:
                continue
            for key in ("qpos", "qvel", "engaged"):
                arrays[key] = np.concatenate([c[key][:, selected_index] for c in self.chunks])
            for key in ("goal", "phase", "variant", "action", "success", "disturbance_delta_v"):
                arrays[key] = np.repeat(np.stack([c[key][selected_index] for c in self.chunks]),
                                        env.task["policy_steps"], axis=0)
            for key in ("completed_updates", "rejected"):
                arrays[key] = np.repeat([c[key] for c in self.chunks], env.task["policy_steps"])
            arrays["time"] = np.concatenate([
                c["elapsed_before"][selected_index] + (np.arange(env.task["policy_steps"]) + 1) * dt
                for c in self.chunks])
            if not np.all(np.diff(arrays["time"]) > 0):
                raise ValueError("Demo spans episode resets; shorten --record-policy-steps")
            np.savez_compressed(self.output / f"world_{row['world']}_motion.npz", **arrays)
        report = {
            "kind": "actual_recurrent_PPO_training_rollout",
            "policy_status": "early stochastic exploration; not a converged grasp policy",
            "worlds": env.worlds, "variants": len(env.bank.variants),
            "selected_worlds": self.selected, "recorded_policy_steps": len(self.chunks),
            "physics_dt": dt, "policy_dt": dt * env.task["policy_steps"],
            "training_progress": asdict(self.trainer.progress), "failure": self.failed,
            "full_batch_substep_diagnostics": self.diagnostics,
            "render_method": "saved measured qpos, not another physics rollout",
            "selection": "first world for each requested scale-1 object, before policy execution",
            "actions": "sampled from PPO teacher; no timed finger or grasp-score script",
            "recorder_sha256": sha256(Path(__file__)),
            "reward_contact_audit": self.reward_audit is not None,
        }
        training.write_json(self.output / "demo_capture.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo-objects", nargs="+", default=[
        "004_sugar_box", "013_apple", "025_mug", "072-b_toy_airplane"])
    parser.add_argument("--record-policy-steps", type=int, default=119)
    parser.add_argument("--audit-reward-contacts", action="store_true",
                        help="Save original GPU contacts and reward terms for every world/step")
    args, remaining = parser.parse_known_args()
    if args.record_policy_steps < 1:
        parser.error("Positive recording duration required")
    if "--trace-wrist" in remaining:
        parser.error("Demo already records speed/mimic; full force trace replaces its observer")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "source_at_run"
    source.mkdir(exist_ok=True)
    for path in [Path(__file__), Path(training.__file__),
                 *sorted((repository_root() / "src/boya_blind_grasp").glob("*.py"))]:
        relative = path.resolve().relative_to(repository_root())
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    recording = None
    original_trainer = training.TeacherPPO

    def make_trainer(env, **kwargs):
        nonlocal recording
        trainer = original_trainer(env, **kwargs)
        recording = Recording(trainer, args.output, args.demo_objects, args.record_policy_steps,
                              args.audit_reward_contacts)
        recording.enable()
        return trainer

    training.TeacherPPO = make_trainer
    sys.argv = [sys.argv[0], *remaining, "--output", str(args.output)]
    try:
        training.main()
    finally:
        if recording is not None:
            recording.export()


if __name__ == "__main__":
    main()
