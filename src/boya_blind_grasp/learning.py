"""Recurrent PPO and online student-rollout DAgger, with explicit episode masks."""

import json
import time as clock
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .arm_reaching import arm_reach_metadata, arm_reach_mode
from .collision_proxies import proxy_mode
from .contact_model import normal_contact_profile
from .datasets import sha256
from .episode_failure import FailureEnd
from .finger_drive import FingerDrive
from .gesture_initialization import initialize_teacher_fingers
from .mesh_normals import polygon_normal_mode
from .networks import Student, Teacher, decode_action, distillation_loss
from .robot import FINGER_JOINTS, integrator_mode, mimic_constraint_mode
from .settling import Settling
from .surfaces import coverage_contact_mode
from .task import PaperTaskEnv


class CPUVectorTask:
    """CPU reference/debug adapter; the reproduction training backend is WarpTask."""

    def __init__(self, bank, worlds=1, *, seed=0, evaluation=False):
        self.envs = [
            PaperTaskEnv(bank, seed=seed + i, evaluation=evaluation) for i in range(worlds)
        ]
        self.bank, self.config, self.worlds = bank, bank.config, worlds
        self.device = torch.device("cpu")
        self.index = self.envs[0].index
        self.finger_limits = torch.tensor(self.index.finger_limits, dtype=torch.float32)
        self.prior = self.envs[0].prior

    def observations(self):
        values = [env.observations() for env in self.envs]
        return {key: torch.tensor(np.stack([value[key] for value in values])) for key in values[0]}

    def reset(self, mask=None, **kwargs):
        mask = np.ones(self.worlds, dtype=bool) if mask is None else np.asarray(mask.cpu())
        for i, env in enumerate(self.envs):
            if mask[i]:
                env.reset(**kwargs)
        return self.observations()

    def step(self, action):
        results = [env.step(item) for env, item in zip(self.envs, action.detach().cpu().numpy())]
        reward = torch.tensor([item[1] for item in results], dtype=torch.float32)
        terminated = torch.tensor([item[2] for item in results])
        truncated = torch.tensor([item[3] for item in results])
        info = {
            "success": torch.tensor([item[4]["success"] for item in results]),
            "attempts": torch.tensor([item[4]["attempts"] for item in results]),
        }
        if self.envs[0].failure_settings.enabled:
            info["failure_reason"] = torch.tensor([item[4]["failure_reason"] for item in results])
        return self.observations(), reward, terminated, truncated, info


def generalized_advantage(reward, value, next_value, terminated, done, gamma, gae_lambda):
    """Bootstrap time limits, but never propagate GAE across an episode reset."""
    advantage = torch.zeros_like(reward)
    carry = torch.zeros_like(reward[-1])
    for time in reversed(range(reward.shape[0])):
        delta = (
            reward[time]
            + gamma * (~terminated[time]).to(value.dtype) * next_value[time]
            - value[time]
        )
        carry = delta + gamma * gae_lambda * (~done[time]).to(value.dtype) * carry
        advantage[time] = carry
    return advantage, advantage + value


def _sequences(tensor, length):
    time, worlds = tensor.shape[:2]
    if time % length:
        raise ValueError("Rollout length must be divisible by recurrent sequence length")
    chunks = tensor.reshape(time // length, length, worlds, *tensor.shape[2:])
    return chunks.transpose(1, 2).flatten(0, 1)


@dataclass
class Progress:
    iterations: int = 0
    transitions: int = 0
    episodes: int = 0
    successful_episodes: int = 0
    failed_episodes: int = 0
    fallen_episodes: int = 0
    unreachable_episodes: int = 0

    def record_episodes(self, done, info):
        self.episodes += int(done.sum())
        self.successful_episodes += int((done & info["success"]).sum())
        self.failed_episodes += int((done & ~info["success"]).sum())
        if "failure_reason" in info:
            # End-reason counts include a later drop after an already achieved
            # success; success itself retains the task's original latched meaning.
            self.fallen_episodes += int((done & (info["failure_reason"] == 1)).sum())
            self.unreachable_episodes += int((done & (info["failure_reason"] == 2)).sum())


class TeacherPPO:
    def __init__(self, env, *, allow_no_prior=False, seed=0, finger_drive_pilot_updates=0):
        if (env.config.get("task", {}).get("spawn_orientation")
                == "verified_support_pose_pool_v1"
                and not env.bank.metadata.get("support_pose_production_compatible")):
            raise ValueError("Support pose pool is diagnostic only; production validation required")
        drive = FingerDrive.from_config(env.config)
        if type(finger_drive_pilot_updates) is not int or not 0 <= finger_drive_pilot_updates <= 4:
            raise ValueError("Finger drive pilot permits at most four updates")
        if drive.enabled and not (
            drive.training_approved
            or (drive.mode == "limited_velocity_v2" and finger_drive_pilot_updates > 0)
        ):
            raise ValueError(
                "Experimental finger drive has no training acceptance; diagnostic only"
            )
        if finger_drive_pilot_updates and not drive.enabled:
            raise ValueError("Finger drive pilot requires the limited_velocity_v2 candidate")
        self.finger_drive_pilot_updates = finger_drive_pilot_updates
        self.finger_drive_acceptance = drive.training_acceptance
        if env.prior is None and not allow_no_prior:
            raise ValueError(
                "Supply a Boya-retargeted PCA prior or explicitly select no-PCA ablation"
            )
        self.env, self.config = env, env.config["ppo"]
        if (
            self.config["rollout_steps"] < 1
            or self.config["sequence_length"] < 1
            or self.config["rollout_steps"] % self.config["sequence_length"]
            or self.config["minibatch_worlds"] < 1
            or self.config["epochs"] < 1
        ):
            raise ValueError("Invalid recurrent PPO rollout/minibatch configuration")
        torch.manual_seed(seed)
        self.teacher = Teacher(len(env.index.contact_bodies), self.config["initial_log_std"]).to(
            env.device
        )
        self.initialization = initialize_teacher_fingers(
            self.teacher, env.finger_limits, env.config, env.prior
        )
        self.optimizer = torch.optim.Adam(
            self.teacher.parameters(), lr=self.config["learning_rate"]
        )
        self.actor_hidden = torch.zeros((1, env.worlds, 256), device=env.device)
        self.critic_hidden = torch.zeros_like(self.actor_hidden)
        self.starts = torch.ones(env.worlds, dtype=torch.bool, device=env.device)
        self.observation = env.reset()
        self.progress = Progress()
        self.seed = seed

    def resume(self, path):
        """Continue model/Adam/progress with fresh episodes and recurrent state.

        Historical checkpoints do not contain physics, RNN or RNG snapshots, so
        this is an optimization continuation rather than an exact trajectory replay.
        """
        if self.progress != Progress():
            raise ValueError("Resume requires a fresh trainer before collecting rollouts")
        checkpoint = load_checkpoint(path, self.env)
        if checkpoint["kind"] != "teacher":
            raise ValueError("Teacher continuation requires a teacher checkpoint")
        if self.finger_drive_pilot_updates or "finger_drive_pilot" in checkpoint:
            raise ValueError("Pilot checkpoints cannot enter formal teacher continuation")
        if checkpoint["configuration"] != self.env.config:
            raise ValueError("Teacher continuation requires identical training configuration")
        if (checkpoint["actual_worlds"] != self.env.worlds
                or checkpoint["backend"] != type(self.env).__name__):
            raise ValueError("Teacher continuation requires the same world count and backend")
        if checkpoint["seed"] != self.seed:
            raise ValueError("Teacher continuation requires the original seed")
        progress = Progress(**checkpoint["progress"])
        if (any(type(value) is not int or value < 0 for value in asdict(progress).values())
                or progress.transitions != (progress.iterations * self.env.worlds
                                            * self.config["rollout_steps"])
                or progress.episodes != progress.successful_episodes + progress.failed_episodes
                or progress.fallen_episodes + progress.unreachable_episodes > progress.episodes):
            raise ValueError("Checkpoint training progress is inconsistent")
        if progress.iterations and not checkpoint["optimizer"]["state"]:
            raise ValueError("Checkpoint has no Adam state for completed updates")
        self.teacher.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.progress = progress
        self.initialization = checkpoint.get("teacher_initialization", {"mode": "random_v1"})
        self.actor_hidden.zero_()
        self.critic_hidden.zero_()
        self.starts.fill_(True)
        self.continuation = {
            "checkpoint": str(Path(path).resolve()),
            "checkpoint_sha256": sha256(path),
            "starting_progress": asdict(progress),
            "restored": ["teacher", "adam", "progress", "teacher_initialization"],
            "episode_state": "fresh_strict_reset",
            "recurrent_state": "zero_at_episode_start",
            "rng_state": "restarted_from_seed; historical checkpoint has no RNG state",
            "exact_trajectory_continuation": False,
        }
        return self.continuation

    @torch.no_grad()
    def collect(self):
        if self.finger_drive_pilot_updates and (
            self.progress.iterations >= self.finger_drive_pilot_updates
            or self.progress.transitions + self.env.worlds * self.config["rollout_steps"]
            > (self.finger_drive_pilot_updates * self.env.worlds * self.config["rollout_steps"])
        ):
            raise RuntimeError("Finger drive pilot rollout budget exhausted")
        records = {
            key: []
            for key in (
                "actor",
                "critic",
                "action",
                "log_prob",
                "value",
                "reward",
                "next_value",
                "terminated",
                "done",
                "starts",
                "actor_hidden",
                "critic_hidden",
            )
        }
        for _ in range(self.config["rollout_steps"]):
            obs = self.observation
            records["actor"].append(obs["teacher"].clone())
            records["critic"].append(obs["critic"].clone())
            records["actor_hidden"].append(self.actor_hidden[0].clone())
            records["critic_hidden"].append(self.critic_hidden[0].clone())
            records["starts"].append(self.starts.clone())
            mean, value, ah, ch = self.teacher(
                obs["teacher"][:, None],
                obs["critic"][:, None],
                self.actor_hidden,
                self.critic_hidden,
            )
            distribution = self.teacher.distribution(mean[:, 0])
            raw = distribution.sample()
            physical = decode_action(raw, self.env.finger_limits)
            following, reward, terminated, truncated, info = self.env.step(physical)
            done = terminated | truncated
            # Evaluate the terminal observation before reset. This RNN evaluation
            # is temporary; the real next step starts from ch, not the peek state.
            critic_feature, _ = self.teacher.critic_gru(following["critic"][:, None], ch)
            next_value = self.teacher.critic(critic_feature)[:, 0, 0]
            for key, item in (
                ("action", raw),
                ("log_prob", distribution.log_prob(raw).sum(-1)),
                ("value", value[:, 0, 0]),
                ("reward", reward),
                ("next_value", next_value),
                ("terminated", terminated),
                ("done", done),
            ):
                records[key].append(item.clone())
            self.progress.transitions += self.env.worlds
            self.progress.record_episodes(done, info)
            keep = (~done)[None, :, None]
            self.actor_hidden, self.critic_hidden = ah * keep, ch * keep
            self.starts = done
            self.observation = self.env.reset(done) if bool(done.any()) else following
        batch = {key: torch.stack(values) for key, values in records.items()}
        if not all(
            bool(torch.isfinite(batch[key]).all())
            for key in ("actor", "critic", "value", "reward", "next_value")
        ):
            raise FloatingPointError("Non-finite PPO trajectory")
        advantage, returns = generalized_advantage(
            batch["reward"],
            batch["value"],
            batch["next_value"],
            batch["terminated"],
            batch["done"],
            self.config["gamma"],
            self.config["gae_lambda"],
        )
        batch["advantage"] = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        batch["returns"] = returns
        return batch

    def update(self, rollout):
        if (self.finger_drive_pilot_updates
                and self.progress.iterations >= self.finger_drive_pilot_updates):
            raise RuntimeError("Finger drive pilot update budget exhausted")
        length = self.config["sequence_length"]
        batch = {key: _sequences(value, length) for key, value in rollout.items()}
        ah = batch["actor_hidden"][:, 0].unsqueeze(0)
        ch = batch["critic_hidden"][:, 0].unsqueeze(0)
        size = len(batch["actor"])
        minibatch = self.config["minibatch_worlds"] * self.config["rollout_steps"] // length
        statistics = []
        for _ in range(self.config["epochs"]):
            permutation = torch.randperm(size, device=self.env.device)
            for start in range(0, size, minibatch):
                indices = permutation[start : start + minibatch]
                mean, value, _, _ = self.teacher.masked_sequence(
                    batch["actor"][indices],
                    batch["critic"][indices],
                    batch["starts"][indices],
                    ah[:, indices],
                    ch[:, indices],
                )
                distribution = self.teacher.distribution(mean)
                log_prob = distribution.log_prob(batch["action"][indices]).sum(-1)
                log_ratio = log_prob - batch["log_prob"][indices]
                ratio = log_ratio.exp()
                advantage = batch["advantage"][indices]
                surrogate = torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1 - self.config["clip"], 1 + self.config["clip"]) * advantage,
                )
                policy_loss = -surrogate.mean()
                value_loss = (value[..., 0] - batch["returns"][indices]).square().mean()
                entropy = distribution.entropy().sum(-1).mean()
                loss = (
                    policy_loss
                    + self.config["value_coefficient"] * value_loss
                    - self.config["entropy_coefficient"] * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(
                    self.teacher.parameters(), self.config["max_grad_norm"], error_if_nonfinite=True
                )
                self.optimizer.step()
                statistics.append(
                    torch.stack(
                        (
                            policy_loss.detach(),
                            value_loss.detach(),
                            entropy.detach(),
                            norm.detach(),
                            ((ratio - 1) - log_ratio).mean().detach(),
                        )
                    )
                )
        self.progress.iterations += 1
        mean = torch.stack(statistics).mean(0).cpu().tolist()
        return dict(
            zip(("policy_loss", "value_loss", "entropy", "gradient_norm", "approx_kl"), mean)
        )

    def save(self, path):
        extra = ({"finger_drive_pilot": {
            "updates_cap": self.finger_drive_pilot_updates,
            "transitions_cap": (self.finger_drive_pilot_updates * self.env.worlds
                                * self.config["rollout_steps"]),
            "formal_training_accepted": False,
        }} if self.finger_drive_pilot_updates else {})
        if self.finger_drive_acceptance and not self.finger_drive_pilot_updates:
            extra["finger_drive_training_acceptance"] = {
                "profile": self.finger_drive_acceptance,
                "formal_training_accepted": True,
                "scope": "simulation training admission; not hardware or convergence",
            }
        if hasattr(self, "continuation"):
            extra["training_continuation"] = self.continuation
        save_checkpoint(
            path, self.env, "teacher", self.teacher, self.optimizer, self.progress, self.seed,
            teacher_initialization=self.initialization,
            **extra,
        )


class Replay:
    def __init__(self, capacity, device):
        if capacity < 1:
            raise ValueError("Positive replay capacity required")
        self.history = torch.empty((capacity, 160), device=device)
        self.action = torch.empty((capacity, 17), device=device)
        self.capacity, self.cursor, self.size = capacity, 0, 0

    def append(self, history, action):
        history, action = history[-self.capacity :], action[-self.capacity :]
        count = len(history)
        index = (torch.arange(count, device=history.device) + self.cursor) % self.capacity
        self.history[index], self.action[index] = history.detach(), action.detach()
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, size):
        if not self.size:
            raise RuntimeError("Cannot sample empty DAgger replay")
        index = torch.randint(self.size, (size,), device=self.history.device)
        return self.history[index], self.action[index]


class OnlineDAgger:
    def __init__(self, env, teacher_checkpoint, *, seed=0):
        self.env, self.config, self.seed = env, env.config["dagger"], seed
        torch.manual_seed(seed)
        checkpoint = load_checkpoint(teacher_checkpoint, env)
        if checkpoint["kind"] != "teacher":
            raise ValueError("DAgger requires a trained teacher checkpoint")
        self.teacher = Teacher(len(env.index.contact_bodies)).to(env.device)
        self.teacher.load_state_dict(checkpoint["model"])
        self.teacher.eval().requires_grad_(False)
        self.teacher_metadata = checkpoint["progress"]
        self.student = Student().to(env.device)
        self.optimizer = torch.optim.Adam(
            self.student.parameters(), lr=self.config["learning_rate"]
        )
        self.replay = Replay(self.config["buffer_capacity"], env.device)
        self.actor_hidden = torch.zeros((1, env.worlds, 256), device=env.device)
        self.critic_hidden = torch.zeros_like(self.actor_hidden)
        self.observation = env.reset()
        self.progress = Progress()

    @torch.no_grad()
    def collect(self):
        for _ in range(self.config["rollout_steps"]):
            obs = self.observation
            # Teacher and student observe the exact same student-visited state.
            teacher_raw, _, ah, ch = self.teacher(
                obs["teacher"][:, None],
                obs["critic"][:, None],
                self.actor_hidden,
                self.critic_hidden,
            )
            labels = decode_action(teacher_raw[:, 0], self.env.finger_limits)
            self.replay.append(obs["student"], labels)
            action = decode_action(self.student(obs["student"]), self.env.finger_limits)
            following, _, terminated, truncated, info = self.env.step(action)
            done = terminated | truncated
            self.actor_hidden, self.critic_hidden = (
                ah * (~done)[None, :, None],
                ch * (~done)[None, :, None],
            )
            self.progress.transitions += self.env.worlds
            self.progress.record_episodes(done, info)
            self.observation = self.env.reset(done) if bool(done.any()) else following

    def update(self):
        losses = []
        for _ in range(self.config["updates_per_rollout"]):
            history, target = self.replay.sample(self.config["batch_size"])
            prediction = decode_action(self.student(history), self.env.finger_limits)
            loss = distillation_loss(prediction, target)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.student.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(loss.detach())
        self.progress.iterations += 1
        return {
            "full_action_mse": float(torch.stack(losses).mean()),
            "replay_samples": self.replay.size,
        }

    def save(self, path):
        save_checkpoint(
            path,
            self.env,
            "student",
            self.student,
            self.optimizer,
            self.progress,
            self.seed,
            teacher_progress=self.teacher_metadata,
        )


def save_checkpoint(path, env, kind, model, optimizer, progress, seed, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prior = env.prior
    checkpoint = {
        "format_version": 1,
        "kind": kind,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "progress": asdict(progress),
        "seed": seed,
        "configuration": env.config,
        "assets": env.bank.metadata,
        "backend": type(env).__name__,
        "actual_worlds": env.worlds,
        "torch": torch.__version__,
        "interface": {
            "finger_joints": list(FINGER_JOINTS),
            "student_input": 160,
            "actions": 17,
            "contact_links": len(env.index.contact_bodies),
        },
        "prior": {
            "mode": "retargeted_pca",
            "mean": prior.mean,
            "basis": prior.basis,
            "beta": prior.beta,
        }
        if prior
        else {"mode": "no_pca_ablation"},
        "claim": "implementation checkpoint; success requires independent evaluation",
        **extra,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path, env, *, require_same_assets=True):
    # Checkpoints are locally generated training artifacts; never load unknown pickles.
    checkpoint = torch.load(path, map_location=env.device, weights_only=False)
    if (FingerDrive.from_config(checkpoint["configuration"]).metadata()
            != FingerDrive.from_config(env.config).metadata()
            or checkpoint["assets"].get("finger_drive")
            != env.bank.metadata.get("finger_drive")):
        raise ValueError("Checkpoint finger drive differs from current task")
    transition = ("gamma_low", "gamma_high", "engage_distance", "object_in_palm")
    if any(checkpoint["configuration"]["task"].get(key) != env.config["task"].get(key)
           for key in transition):
        raise ValueError(
            "Checkpoint grasp transition or palm offset settings differ from current task")
    if (FailureEnd.from_task(checkpoint["configuration"]["task"]).metadata()
            != FailureEnd.from_task(env.config["task"]).metadata()
            or checkpoint["assets"].get("failure_end") != env.bank.metadata.get("failure_end")):
        raise ValueError("Checkpoint episode failure termination differs from current task")
    if (arm_reach_mode(checkpoint["configuration"]["task"])
            != arm_reach_mode(env.config["task"])
            or arm_reach_metadata(checkpoint["configuration"]["task"])
            != arm_reach_metadata(env.config["task"])
            or checkpoint["assets"].get("arm_reach_mode", "initial_estimate")
            != env.bank.metadata.get("arm_reach_mode", "initial_estimate")):
        raise ValueError("Checkpoint arm reach estimate mode differs from current task")
    if (coverage_contact_mode(checkpoint["configuration"]["task"])
            != coverage_contact_mode(env.config["task"])
            or checkpoint["assets"].get("coverage_contact_mode", "hand_midpoint_v1")
            != env.bank.metadata.get("coverage_contact_mode", "hand_midpoint_v1")):
        raise ValueError("Checkpoint coverage contact mode differs from current task")
    if (mimic_constraint_mode(checkpoint["configuration"]["simulation"])
            != mimic_constraint_mode(env.config["simulation"])
            or checkpoint["assets"].get("mimic_constraints")
            != env.bank.metadata.get("mimic_constraints")):
        raise ValueError("Checkpoint Boya mimic constraints differ from current task")
    if (proxy_mode(checkpoint["configuration"]["objects"])
            != proxy_mode(env.config["objects"])
            or checkpoint["assets"].get("collision_representation", "single_hull_v1")
            != env.bank.metadata.get("collision_representation", "single_hull_v1")):
        raise ValueError("Checkpoint object collision representation differs from current task")
    if (require_same_assets and checkpoint["assets"].get("collision_proxy_manifest_sha256")
            != env.bank.metadata.get("collision_proxy_manifest_sha256")):
        raise ValueError("Checkpoint collision proxy assets differ from current task")
    if (integrator_mode(checkpoint["configuration"]["simulation"])
            != integrator_mode(env.config["simulation"])
            or checkpoint["assets"].get("integrator", "implicitfast")
            != env.bank.metadata.get("integrator", "implicitfast")):
        raise ValueError("Checkpoint physics integrator differs from current task")
    if checkpoint["assets"].get("collision_spawn") != env.bank.metadata.get("collision_spawn"):
        raise ValueError("Checkpoint collision spawn geometry differs from current task")
    previous_settling = Settling.from_task(checkpoint["configuration"]["task"])
    current_settling = Settling.from_task(env.config["task"])
    if "pose_window_v1" in (previous_settling.mode, current_settling.mode):
        if previous_settling != current_settling:
            raise ValueError("Checkpoint reset acceptance differs from current task")
    previous_reference = checkpoint["configuration"]["task"].get("palm_ik_reference", "measured")
    current_reference = env.config["task"].get("palm_ik_reference", "measured")
    if previous_reference != current_reference:
        raise ValueError("Checkpoint palm IK reference differs from current task")
    previous_pose = checkpoint["assets"].get("spawn_orientation", "mesh_frame")
    current_pose = env.bank.metadata.get("spawn_orientation", "mesh_frame")
    if previous_pose != current_pose:
        raise ValueError("Checkpoint object spawn orientation differs from current task")
    if current_pose == "verified_support_pose_pool_v1":
        for key in ("support_pose_sampling", "support_pose_max_attempts"):
            if checkpoint["assets"].get(key) != env.bank.metadata.get(key):
                raise ValueError("Checkpoint support pose sampling/retry policy differs")
    if (require_same_assets and current_pose != "mesh_frame"
            and checkpoint["assets"].get("support_pose_catalog_sha256")
            != env.bank.metadata.get("support_pose_catalog_sha256")):
        raise ValueError("Checkpoint support pose catalog differs from current task")
    if (normal_contact_profile(checkpoint["configuration"]["simulation"])
            != normal_contact_profile(env.config["simulation"])
            or checkpoint["assets"].get("normal_contact_profile", "geom_defaults")
            != env.bank.metadata.get("normal_contact_profile", "geom_defaults")):
        raise ValueError("Checkpoint normal contact profile differs from current task")
    if (normal_contact_profile(env.config["simulation"]) == "discrete_resolved_v1"
            and checkpoint["configuration"]["task"]["physics_dt"]
            != env.config["task"]["physics_dt"]):
        raise ValueError("Checkpoint resolved normal contact timestep differs from current task")
    if (polygon_normal_mode(checkpoint["configuration"]["simulation"])
            != polygon_normal_mode(env.config["simulation"])
            or checkpoint["assets"].get("mesh_polygon_normal_mode", "compiled")
            != env.bank.metadata.get("mesh_polygon_normal_mode", "compiled")):
        raise ValueError("Checkpoint mesh polygon normal mode differs from current task")
    if checkpoint["assets"].get("warp_collision_kernel", "legacy") != (
        env.bank.metadata.get("warp_collision_kernel", "legacy")
    ):
        raise ValueError("Checkpoint Warp collision kernel differs from current task")
    if checkpoint["assets"].get("collision_mesh_compilation", "referenced_only_legacy") != (
        env.bank.metadata.get("collision_mesh_compilation", "referenced_only_legacy")
    ):
        raise ValueError("Checkpoint object collision compilation differs from current task")
    if checkpoint["assets"].get("object_frame") != env.bank.metadata.get("object_frame"):
        raise ValueError("Checkpoint object coordinate convention differs from current task")
    if checkpoint["assets"].get("wrist_constraints") != env.bank.metadata.get("wrist_constraints"):
        raise ValueError("Checkpoint wrist constraint model differs from current task")
    expected = [
        {k: item[k] for k in ("id", "scale", "source_sha256")}
        for item in env.bank.metadata["objects"]
    ]
    if require_same_assets and checkpoint["assets"]["objects"] != expected:
        raise ValueError("Checkpoint object assets/scales differ from current environment")
    if checkpoint["interface"] != {
        "finger_joints": list(FINGER_JOINTS),
        "student_input": 160,
        "actions": 17,
        "contact_links": len(env.index.contact_bodies),
    }:
        raise ValueError("Checkpoint robot/policy interface differs")
    prior = checkpoint["prior"]
    if prior["mode"] == "no_pca_ablation":
        if env.prior is not None:
            raise ValueError("Checkpoint and environment prior modes differ")
    elif (
        env.prior is None
        or not np.allclose(prior["mean"], env.prior.mean)
        or not np.allclose(prior["basis"], env.prior.basis)
        or prior["beta"] != env.prior.beta
    ):
        raise ValueError("Checkpoint and environment PCA priors differ")
    return checkpoint


def run_training(trainer, iterations, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if iterations < 1:
        raise ValueError("Positive training iteration count required")
    started = clock.monotonic()
    with (output / "metrics.jsonl").open("a") as log:
        for _ in range(iterations):
            rollout = trainer.collect()
            metrics = (
                trainer.update(rollout) if isinstance(trainer, TeacherPPO) else trainer.update()
            )
            record = {
                **asdict(trainer.progress),
                **metrics,
                "wall_seconds": clock.monotonic() - started,
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            trainer.save(output / "latest.pt")
    return record
