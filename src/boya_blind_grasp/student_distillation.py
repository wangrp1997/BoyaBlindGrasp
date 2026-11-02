"""Paired online DAgger with explicit observations and verified continuation.

Both conditions execute the student and query the same frozen teacher at the
student-visited states. Continuation preserves student/Adam/replay/sampling RNG
and completed progress, but starts fresh strictly reset physics and teacher GRUs.
"""

import hashlib
import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .fingertip_force import StudentObservations
from .learning import Progress, load_checkpoint
from .networks import Student, Teacher, decode_action, distillation_loss, mlp
from .robot import FINGER_JOINTS


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def state_fingerprint(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tree_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: tree_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tree_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(tree_cpu(item) for item in value)
    return value


class DistilledStudent(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.actor = mlp(input_size, 17)

    def forward(self, observation):
        return self.actor(observation)


def initialize_student(input_size, seed):
    """Shared downstream parameters; force columns start at zero in both B/C."""
    if input_size not in (75, 160, 235):
        raise ValueError("Unknown student input size")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = Student()
        result = DistilledStudent(input_size)
        state = base.state_dict()
        with torch.no_grad():
            for key, parameter in result.state_dict().items():
                if key == "actor.0.weight":
                    parameter.zero_()
                    if input_size != 75:
                        parameter[:, :160].copy_(state[key])
                else:
                    parameter.copy_(state[key])
    return result


class StudentReplay:
    def __init__(self, capacity, width, device, seed):
        if capacity < 1 or width not in (75, 160, 235):
            raise ValueError("Invalid student replay capacity or width")
        self.capacity, self.width, self.cursor, self.size = capacity, width, 0, 0
        self.history = torch.empty((capacity, width), device=device)
        self.action = torch.empty((capacity, 17), device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def append(self, history, action):
        if history.ndim != 2 or history.shape[1] != self.width:
            raise ValueError("Student replay observation width differs")
        if action.shape != (len(history), 17):
            raise ValueError("Student replay action dimensions differ")
        if not bool(torch.isfinite(history).all() & torch.isfinite(action).all()):
            raise FloatingPointError("Non-finite DAgger sample")
        history, action = history[-self.capacity:], action[-self.capacity:]
        count = len(history)
        index = (torch.arange(count, device=history.device) + self.cursor) % self.capacity
        self.history[index], self.action[index] = history.detach(), action.detach()
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, count):
        if not self.size:
            raise ValueError("Empty DAgger replay")
        index = torch.randint(self.size, (count,), device=self.history.device,
                              generator=self.generator)
        return self.history[index], self.action[index]

    def state_dict(self):
        return {"capacity": self.capacity, "width": self.width,
                "cursor": self.cursor, "size": self.size,
                "history": self.history[:self.size], "action": self.action[:self.size],
                "sampling_rng": self.generator.get_state()}

    def load_state_dict(self, state):
        if (state["capacity"], state["width"]) != (self.capacity, self.width):
            raise ValueError("Resumed replay capacity/observation width differs")
        size, cursor = state["size"], state["cursor"]
        if not (0 <= size <= self.capacity and 0 <= cursor < self.capacity):
            raise ValueError("Invalid replay cursor/size")
        if size < self.capacity and cursor != size:
            raise ValueError("Partial replay cursor differs from its valid prefix")
        if state["history"].shape != (size, self.width) or state["action"].shape != (size, 17):
            raise ValueError("Resumed replay tensor shape differs")
        if not bool(torch.isfinite(state["history"]).all()
                    & torch.isfinite(state["action"]).all()):
            raise ValueError("Non-finite resumed replay")
        self.history[:size].copy_(state["history"])
        self.action[:size].copy_(state["action"])
        self.size, self.cursor = size, cursor
        self.generator.set_state(state["sampling_rng"].cpu())


class StudentDAgger:
    def __init__(self, env, teacher_checkpoint, mode, *, seed=0, force_scale_n=10.0):
        self.env = StudentObservations(env, mode, force_scale_n=force_scale_n)
        self.contract, self.seed = self.env.contract, seed
        self.config = env.config["dagger"]
        self.teacher_path = Path(teacher_checkpoint).resolve()
        self.teacher_sha256 = file_sha256(self.teacher_path)
        saved = load_checkpoint(self.teacher_path, env)
        if saved["kind"] != "teacher":
            raise ValueError("DAgger needs a teacher checkpoint")
        self.teacher = Teacher(len(env.index.contact_bodies)).to(env.device)
        self.teacher.load_state_dict(saved["model"])
        self.teacher.eval().requires_grad_(False)
        self.teacher_progress = saved["progress"]
        self.teacher_initial_fingerprint = state_fingerprint(self.teacher)
        self.student = initialize_student(self.contract["input_size"], seed).to(env.device)
        self.optimizer = torch.optim.Adam(self.student.parameters(),
                                          lr=self.config["learning_rate"])
        self.replay = StudentReplay(self.config["buffer_capacity"],
                                   self.contract["input_size"], env.device, seed + 101)
        self.actor_hidden = torch.zeros((1, env.worlds, 256), device=env.device)
        self.critic_hidden = torch.zeros_like(self.actor_hidden)
        self.observation = self.env.reset()
        self.progress = Progress()
        self.last_collection = {}

    @torch.no_grad()
    def collect(self, before_step=None, after_step=None):
        rows = []
        for _ in range(self.config["rollout_steps"]):
            obs = self.observation
            raw, _, ah, ch = self.teacher(obs["teacher"][:, None], obs["critic"][:, None],
                                          self.actor_hidden, self.critic_hidden)
            labels = decode_action(raw[:, 0], self.env.finger_limits)
            feature = obs["student_policy"]
            self.replay.append(feature, labels)
            action = decode_action(self.student(feature), self.env.finger_limits)
            if before_step:
                before_step(action, labels, feature)
            result = self.env.step(action)
            following, reward, terminated, truncated, info = result
            done = terminated | truncated
            self.actor_hidden = ah * (~done)[None, :, None]
            self.critic_hidden = ch * (~done)[None, :, None]
            self.progress.transitions += self.env.worlds
            self.progress.record_episodes(done, info)
            rows.append(torch.stack((reward.mean(), labels[:, -1].mean(),
                                     action[:, -1].mean(),
                                     self.env.force_n.abs().max())))
            if after_step:
                after_step(result)
            self.observation = self.env.reset(done) if bool(done.any()) else following
        sampled = torch.stack(rows).cpu().numpy()
        self.last_collection = {
            "rollout_reward_mean": float(sampled[:, 0].mean()),
            "teacher_score_mean": float(sampled[:, 1].mean()),
            "student_score_mean": float(sampled[:, 2].mean()),
            "fingertip_force_abs_max_n": float(sampled[:, 3].max()),
        }
        return self.last_collection

    def update(self):
        losses = []
        for _ in range(self.config["updates_per_rollout"]):
            history, target = self.replay.sample(self.config["batch_size"])
            prediction = decode_action(self.student(history), self.env.finger_limits)
            loss = distillation_loss(prediction, target)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = nn.utils.clip_grad_norm_(self.student.parameters(), 1.0,
                                               error_if_nonfinite=True)
            self.optimizer.step()
            error = (prediction.detach() - target).square()
            losses.append(torch.stack((loss.detach(), error[:, :16].mean(),
                                       error[:, 16].mean(), gradient.detach())))
        result = torch.stack(losses).mean(0).cpu().tolist()
        self.progress.iterations += 1
        return {**dict(zip(("full_action_mse", "finger_target_mse", "score_mse",
                            "gradient_norm"), result)), "replay_samples": self.replay.size}

    def teacher_unchanged(self):
        return (state_fingerprint(self.teacher) == self.teacher_initial_fingerprint
                and not any(p.requires_grad for p in self.teacher.parameters()))

    def checkpoint(self, *, extra=None, include_replay=True):
        if not self.teacher_unchanged():
            raise RuntimeError("Frozen teacher changed")
        prior = self.env.prior
        result = {
            "format_version": 2, "kind": "student", "seed": self.seed,
            "model": self.student.state_dict(), "optimizer": self.optimizer.state_dict(),
            "progress": asdict(self.progress), "configuration": self.env.config,
            "assets": self.env.bank.metadata, "backend": type(self.env.env).__name__,
            "actual_worlds": self.env.worlds, "torch": str(torch.__version__),
            "interface": {"finger_joints": list(FINGER_JOINTS),
                          "student_input": self.contract["input_size"], "actions": 17,
                          "contact_links": len(self.env.index.contact_bodies)},
            "observation_contract": self.contract,
            "teacher_sha256": self.teacher_sha256, "teacher_progress": self.teacher_progress,
            "teacher_model_fingerprint": self.teacher_initial_fingerprint,
            "prior": ({"mode": "retargeted_pca", "mean": prior.mean,
                       "basis": prior.basis, "beta": prior.beta}
                      if prior else {"mode": "no_pca_ablation"}),
            "continuation_semantics": "student/Adam/replay/sampling RNG/progress preserved; "
                                      "fresh strict physics/environment RNG and zero teacher GRUs",
            "extra": extra or {},
        }
        if include_replay:
            result["replay"] = self.replay.state_dict()
        return tree_cpu(result)

    def resume(self, path):
        saved = read_student_checkpoint(path)
        if saved["observation_contract"] != self.contract:
            raise ValueError("Student observation contract differs")
        if saved["teacher_sha256"] != self.teacher_sha256:
            raise ValueError("Source teacher differs")
        if saved["teacher_model_fingerprint"] != self.teacher_initial_fingerprint:
            raise ValueError("Teacher model fingerprint differs")
        if saved["configuration"] != self.env.config or saved["assets"] != self.env.bank.metadata:
            raise ValueError("Student environment configuration/assets differ")
        if saved["actual_worlds"] != self.env.worlds or saved["seed"] != self.seed:
            raise ValueError("Student world count/seed differs")
        if "replay" not in saved:
            raise ValueError("Evaluation-only student has no continuation replay")
        self.student.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.replay.load_state_dict(saved["replay"])
        self.progress = Progress(**saved["progress"])
        self.actor_hidden.zero_()
        self.critic_hidden.zero_()
        return saved

    def save(self, path, *, extra=None, include_replay=True):
        write_student_checkpoint(path, self.checkpoint(extra=extra, include_replay=include_replay))


def write_student_checkpoint(path, payload):
    """Verify the new file before publishing, retaining one verified predecessor."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    checked = torch.load(temporary, map_location="cpu", weights_only=False)
    validate_student_payload(checked)
    if checked["progress"] != payload["progress"]:
        raise ValueError("Checkpoint readback progress differs")
    digest = file_sha256(temporary)
    if path.exists() and path.with_suffix(path.suffix + ".sha256.json").exists():
        read_student_checkpoint(path)
        previous = path.with_name(path.stem + ".previous" + path.suffix)
        path.replace(previous)
        path.with_suffix(path.suffix + ".sha256.json").replace(
            previous.with_suffix(previous.suffix + ".sha256.json"))
    temporary.replace(path)
    sync_directory(path.parent)
    durable_json(path.with_suffix(path.suffix + ".sha256.json"), {
        "sha256": digest, "bytes": path.stat().st_size, "progress": checked["progress"],
    })


def validate_student_payload(saved):
    if saved.get("kind") != "student" or saved.get("format_version") != 2:
        raise ValueError("Version-2 student checkpoint required")
    width = saved["observation_contract"]["input_size"]
    if saved["interface"]["student_input"] != width or width not in (75, 160, 235):
        raise ValueError("Student checkpoint observation dimensions differ")
    if saved["model"]["actor.0.weight"].shape != (256, width):
        raise ValueError("Student checkpoint model width differs")
    if not all(bool(torch.isfinite(t).all()) for t in saved["model"].values()):
        raise ValueError("Non-finite student model")


def read_student_checkpoint(path):
    # Only locally created, explicitly selected checkpoints are accepted.
    path = Path(path)
    receipt = json.loads(path.with_suffix(path.suffix + ".sha256.json").read_text())
    if file_sha256(path) != receipt["sha256"] or path.stat().st_size != receipt["bytes"]:
        raise ValueError("Student checkpoint checksum differs")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    validate_student_payload(saved)
    if saved["progress"] != receipt["progress"]:
        raise ValueError("Student checkpoint receipt progress differs")
    return saved
