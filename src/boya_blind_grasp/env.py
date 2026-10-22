"""Single-world dynamics/reference environment, before vectorized RL training.

The primitive task checks architecture and physics. Reward coverage is currently
object-contact link coverage, not the paper's verified inner-surface coverage.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .control import GraspFSM, PalmController, Phase, VelocityTarget
from .observations import JointHistory, PosturePrior
from .robot import (
    FINGER_JOINTS,
    HOME,
    MIMIC_JOINTS,
    RobotIndex,
    configure_wrist_constraints,
    repository_root,
)


@dataclass(frozen=True)
class TaskConfig:
    # Boya mimic accuracy needs smaller steps than the paper's 4 ms.
    physics_dt: float = 0.001
    policy_steps: int = 84
    episode_seconds: float = 10.0
    spawn: tuple = (0.0, -0.025, 0.631)
    reach_offset_world: tuple = (-0.10, 0.0, 0.10)
    lift_height: float = 0.20
    engage_distance: float = 0.18
    finger_speed: float = 1.5
    slowdown_distance: float = 0.15
    goal_tolerance: float = 0.10
    hold_seconds: float = 2.0
    gamma_low: float = 0.35
    gamma_high: float = 0.65

    def __post_init__(self):
        if self.physics_dt <= 0 or self.policy_steps < 1 or self.episode_seconds <= 0:
            raise ValueError("Positive timestep, policy steps, and episode duration required")

    @property
    def policy_dt(self):
        return self.physics_dt * self.policy_steps


class BlindGraspEnv:
    def __init__(
        self, scene: Path | None = None, config=TaskConfig(), prior: PosturePrior | None = None
    ):
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(
            str(scene or repository_root() / "assets/scene.xml")
        )
        self.model.opt.timestep = config.physics_dt
        configure_wrist_constraints(self.model)
        self.data = mujoco.MjData(self.model)
        self.index = RobotIndex(self.model)
        self.palm = PalmController(self.model, self.index, HOME)
        self.history = JointHistory()
        self.prior = prior
        self.reset()

    def reset(self, seed=0):
        # A deterministic primitive scene; object/domain randomization is not yet implemented.
        self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.index.palm_qpos] = HOME
        self.open_pose = np.zeros(16)
        # Explicitly named bootstrap pregrasp; not a paper-derived tuned posture.
        self.open_pose[[0, 1]] = [0.15, 0.15]
        self.data.qpos[self.index.finger_qpos] = self.open_pose
        for child, parent in MIMIC_JOINTS:
            self.data.qpos[self.model.joint(child).qposadr] = self.data.qpos[
                self.model.joint(parent).qposadr
            ]
        self.data.qpos[self.index.object_qpos : self.index.object_qpos + 3] = self.config.spawn
        self.data.ctrl[self.index.palm_act] = HOME
        self.data.ctrl[self.index.finger_act] = self.open_pose
        mujoco.mj_forward(self.model, self.data)
        self.finger_target = VelocityTarget(
            self.open_pose, self.config.finger_speed, self.config.slowdown_distance
        )
        self.palm_command = HOME.copy()
        self.history.reset(self.open_pose, self.open_pose)
        self.fsm = GraspFSM(self.config.gamma_low, self.config.gamma_high)
        self.engaged = False
        self.elapsed = 0.0
        self.hold_time = 0.0
        self.success = False
        self.object_estimate = np.array(self.config.spawn, dtype=float)
        self.reach_position = self.object_estimate + self.config.reach_offset_world
        self.reach_rotation = self.data.site_xmat[self.index.palm_site].reshape(3, 3).copy()
        self.goal = self.object_estimate + [0, 0, self.config.lift_height]
        self.rest_height = self.object_estimate[2]
        return self.history.observation()

    def teacher_observation(self):
        contacts, _ = self._contacts()
        rotation = self.data.site_xmat[self.index.palm_site].reshape(3, 3)
        relative = rotation.T @ (
            self.data.xpos[self.index.object_body] - self.data.site_xpos[self.index.palm_site]
        )
        return np.r_[contacts, relative, self.data.qpos[self.index.finger_qpos]].astype(np.float32)

    def critic_observation(self):
        return np.r_[
            self.teacher_observation(),
            self.data.xpos[self.index.object_body],
            self.data.qvel[self.index.object_dof : self.index.object_dof + 3],
        ].astype(np.float32)

    def _contacts(self):
        any_contacts = np.zeros(len(self.index.contact_bodies))
        object_contacts = np.zeros_like(any_contacts)
        lookup = {body: i for i, body in enumerate(self.index.contact_bodies)}
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])
            for hand, other in ((a, b), (b, a)):
                if hand in lookup and other not in lookup:
                    any_contacts[lookup[hand]] = 1
                    if other == self.index.object_body:
                        object_contacts[lookup[hand]] = 1
        return any_contacts, object_contacts

    def step(self, action, *, observer=None):
        """Physical joint targets [rad] followed by grasp score in [0, 1]."""
        action = np.asarray(action, dtype=float)
        if action.shape != (17,) or not np.all(np.isfinite(action)) or not 0 <= action[-1] <= 1:
            raise ValueError("Expected 16 finite finger targets + grasp score in [0, 1]")
        if self.elapsed >= self.config.episode_seconds:
            raise RuntimeError("Episode ended; call reset()")
        limits = self.index.finger_limits
        target = action[:16]
        if self.prior is not None:
            target = self.prior.project(target)
        target = np.clip(target, limits[:, 0], limits[:, 1])
        phase = self.fsm.update(float(action[-1])) if self.engaged else Phase.REACH
        palm_goal = self.reach_position.copy()
        if phase == Phase.LIFT:
            palm_goal[2] += self.config.lift_height
        for _ in range(self.config.policy_steps):
            if (
                np.linalg.norm(self.data.site_xpos[self.index.palm_site] - self.object_estimate)
                < self.config.engage_distance
            ):
                self.engaged = True
            self.palm_command = self.palm.command(
                self.data, self.palm_command, palm_goal, self.reach_rotation, self.config.physics_dt
            )
            # External enable overrides targets with pregrasp; no reset-to-measured on contact.
            qcmd = self.finger_target.step(
                target if self.engaged else self.open_pose, self.config.physics_dt
            )
            self.data.ctrl[self.index.palm_act] = self.palm_command
            self.data.ctrl[self.index.finger_act] = qcmd
            mujoco.mj_step(self.model, self.data)
            if observer is not None:
                observer(self)
            near_goal = (
                np.linalg.norm(
                    self.data.qpos[self.index.object_qpos : self.index.object_qpos + 3] - self.goal
                )
                < self.config.goal_tolerance
            )
            self.hold_time = self.hold_time + self.config.physics_dt if near_goal else 0.0
            self.success |= self.hold_time >= self.config.hold_seconds
        # Refresh kinematics/contact caches for the final integrated state.
        mujoco.mj_forward(self.model, self.data)
        self.elapsed += self.config.policy_dt
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            raise FloatingPointError("Non-finite simulator state")
        self.history.append(self.data.qpos[self.index.finger_qpos], self.finger_target.q)
        _, object_contacts = self._contacts()
        terms = {
            "coverage_proxy": float(object_contacts.sum()),
            "height": float(
                np.clip(
                    self.data.xpos[self.index.object_body, 2] - self.rest_height,
                    0,
                    self.config.lift_height,
                )
            ),
            "hold": float(
                np.linalg.norm(self.data.xpos[self.index.object_body] - self.goal)
                < self.config.goal_tolerance
            ),
        }
        # Unit weights are bootstrap settings, not the unpublished paper weights.
        reward = sum(terms.values()) * self.config.policy_dt
        return (
            self.history.observation(),
            reward,
            self.success,
            (self.elapsed >= self.config.episode_seconds),
            {
                "phase": self.fsm.phase.value,
                "engaged": self.engaged,
                "reward_terms": terms,
                "success": self.success,
            },
        )


def scripted_action(env, score=0.0):
    """Diagnostic closure, not a learned policy or reproduction result."""
    target = env.open_pose.copy()
    for i, name in enumerate(FINGER_JOINTS):
        if name.endswith(("J3", "J2", "J1")):
            target[i] = 0.45
    return np.r_[target, score]
