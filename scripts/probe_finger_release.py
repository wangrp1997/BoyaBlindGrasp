"""Observe one full-batch finger event, then open and retreat without a reset.

Only commanded targets change in the release branch. The physical model and
integration state are never clipped, teleported, or replaced. This is an
engineering load-release diagnostic, not a training task or a grasp policy.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import FINGER_JOINTS, MIMIC_JOINTS, repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


@wp.kernel
def contact_gaps(
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    distance: wp.array(dtype=float),
    geoms: wp.array(dtype=wp.vec2i),
    slots: wp.array(dtype=int),
    geom_kind: wp.array(dtype=int),
    minimum: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    slot = slots[world[i]]
    a, b = geoms[i][0], geoms[i][1]
    if slot < 0 or a < 0 or b < 0:
        return
    ka, kb = geom_kind[a], geom_kind[b]
    category = int(-1)
    if ka == 1 or kb == 1:
        other = kb
        if kb == 1:
            other = ka
        category = 3  # hand-other
        if other == 2:
            category = 0  # hand-object
        elif other == 3:
            category = 1  # hand-table
        elif other == 1:
            category = 2  # hand-hand
    if category >= 0:
        wp.atomic_min(minimum, slot, category, distance[i])


class FingerEventProbe:
    """Selected-world trace with exact J^T f constraint-type decomposition."""

    def __init__(self, env, worlds):
        self.worlds = env.tensor(worlds, dtype=torch.long)
        self.dofs = env.tensor(env.index.finger_dofs, dtype=torch.long)
        self.qpos = env.tensor(env.index.finger_qpos, dtype=torch.long)
        self.index = 0
        shape = (env.task["policy_steps"], len(worlds))
        self.fields = {
            "qpos": torch.empty((*shape, env.qpos.shape[-1]), device=env.device),
            "finger_command": torch.empty((*shape, 16), device=env.device),
            "command_velocity": torch.empty((*shape, 16), device=env.device),
            "drive_velocity": torch.empty((*shape, 16), device=env.device),
            "velocity_before": torch.empty((*shape, 16), device=env.device),
            "angle_before": torch.empty((*shape, 16), device=env.device),
            "palm_position": torch.empty((*shape, 3), device=env.device),
            "constraint_by_type": torch.empty((*shape, 16, 8), device=env.device),
            "contact_min_distance": torch.empty((*shape, 4), device=env.device),
            **{name: torch.empty((*shape, env.qvel.shape[-1]), device=env.device)
               for name in ("qvel", "qacc", "qfrc_actuator", "qfrc_constraint",
                            "qfrc_passive", "qfrc_applied", "qfrc_bias")},
        }
        self.rows = torch.arange(env.physics.data.njmax, device=env.device)[None, :]
        self.offsets = torch.arange(env.qvel.shape[-1], device=env.device)[None, None, :]
        self.sparse_width_excess = torch.zeros((), dtype=torch.long, device=env.device)
        slots = np.full(env.worlds, -1, dtype=np.int32)
        slots[worlds] = np.arange(len(worlds))
        self.slots = wp.array(slots, dtype=int, device=env.physics.device)
        model = env.reference.model
        kinds = np.zeros(model.ngeom, dtype=np.int32)
        kinds[np.isin(model.geom_bodyid, env.index.contact_bodies)] = 1
        kinds[model.geom_bodyid == env.index.object_body] = 2
        kinds[model.geom("table").id] = 3
        self.geom_kind = wp.array(kinds, dtype=int, device=env.physics.device)
        self.gaps = torch.empty((len(worlds), 4), device=env.device)

    def begin(self, env, velocity):
        i, w = self.index, self.worlds
        self.fields["finger_command"][i].copy_(env.finger_command[w])
        self.fields["command_velocity"][i].copy_(env.finger_velocity[w])
        self.fields["drive_velocity"][i].copy_(env.finger_motor.velocity_request[w])
        self.fields["velocity_before"][i].copy_(env.qvel[w][:, self.dofs])
        self.fields["angle_before"][i].copy_(env.qpos[w][:, self.qpos])
        self.fields["palm_position"][i].copy_(env.site_position[w])

    def constraint_components(self, env):
        d, w = env.physics.data, self.worlds
        types = wp.to_torch(d.efc.type)[w].long()
        active = self.rows < wp.to_torch(d.nefc)[w, None]
        force = wp.to_torch(d.efc.force)[w]
        jacobian = wp.to_torch(d.efc.J)[w]
        if not env.physics.model.is_sparse:
            dense = jacobian[:, :, self.dofs]
            return torch.stack([
                (dense * force[:, :, None]).masked_fill(
                    ~(active & (types == kind))[:, :, None], 0).sum(1)
                for kind in range(8)
            ], dim=-1)
        addresses = wp.to_torch(d.efc.J_rowadr)[w].long()
        counts = wp.to_torch(d.efc.J_rownnz)[w].long()
        width = jacobian.shape[-1]
        address = (addresses[:, :, None] + self.offsets).clamp(0, width - 1)
        address = address.flatten(1)
        values = jacobian[:, 0].gather(1, address).reshape(
            len(w), d.njmax, -1)
        columns = wp.to_torch(d.efc.J_colind)[w, 0].long().gather(1, address).reshape_as(
            values)
        valid = (active[:, :, None] & (self.offsets < counts[:, :, None])
                 & (types[:, :, None] >= 0) & (types[:, :, None] < 8))
        contribution = (values * force[:, :, None]).masked_fill(~valid, 0)
        index = (columns.clamp(0, env.qvel.shape[-1] - 1) * 8
                 + types.clamp(0, 7)[:, :, None]).flatten(1)
        result = torch.zeros((len(w), env.qvel.shape[-1] * 8), device=env.device)
        result.scatter_add_(1, index, contribution.flatten(1))
        self.sparse_width_excess.copy_(torch.maximum(
            self.sparse_width_excess,
            (counts.masked_fill(~active, 0) - env.qvel.shape[-1]).clamp_min(0).max(),
        ))
        return result.reshape(len(w), env.qvel.shape[-1], 8)[:, self.dofs]

    def end(self, env, substep):
        d = env.physics.data
        for name in ("qpos", "qvel", "qacc", "qfrc_actuator", "qfrc_constraint",
                     "qfrc_passive", "qfrc_applied", "qfrc_bias"):
            self.fields[name][substep].copy_(wp.to_torch(getattr(d, name))[self.worlds])
        self.fields["constraint_by_type"][substep].copy_(self.constraint_components(env))
        self.gaps.fill_(torch.inf)
        wp.launch(contact_gaps, dim=d.contact.dist.shape[0], inputs=[
            d.nacon, d.contact.worldid, d.contact.dist, d.contact.geom,
            self.slots, self.geom_kind, wp.from_torch(self.gaps),
        ], device=env.physics.device)
        self.fields["contact_min_distance"][substep].copy_(self.gaps)
        self.index = (substep + 1) % env.task["policy_steps"]


def scripted_action(env, time):
    action = torch.zeros((env.worlds, 17), device=env.device)
    target = env.open_pose.clone()
    if 2.016 <= time < 6.048 or time >= 8.064:
        for j, name in enumerate(FINGER_JOINTS):
            if name.endswith(("J3", "J2", "J1")):
                target[j] = 0.9
    action[:, :16] = target
    return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-seconds", type=float, default=4.032)
    parser.add_argument("--no-release", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(args.baseline_report.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(baseline["configuration_path"])
    original_config = json.loads((args.baseline_report.parent / "configuration.json").read_text())
    config["prior"]["path"] = original_config["prior"]["path"]
    config["randomization"]["disturbance_probability"] = 0.0
    if config != original_config:
        raise ValueError("Release probe configuration differs from baseline")
    torch.set_num_threads(2)
    bank = ObjectBank(Path("datasets"), config)
    env = WarpTask(bank, worlds=baseline["worlds"], seed=0)
    variants = torch.arange(env.worlds, device=env.device) % len(bank.variants)
    env.reset(variant=variants, randomize=True)
    world = baseline["angle_peak"]["world"]
    probe = FingerEventProbe(env, [world])
    env.wrist_trace = probe
    env.physics_graph = None
    release_step = int(np.ceil(baseline["angle_peak"]["time_s"] / env.policy_dt))
    release_time = release_step * env.policy_dt
    steps = release_step + int(np.ceil(args.release_seconds / env.policy_dt))
    release_mask = torch.zeros(env.worlds, dtype=torch.bool, device=env.device)
    retreat = env.site_position.clone()
    native_palm_velocity = env.palm_velocity

    def release_palm_velocity(goal):
        return native_palm_velocity(torch.where(release_mask[:, None], retreat, goal))

    env.palm_velocity = release_palm_velocity
    sources = {}
    for name in ("scripts/probe_finger_release.py", "scripts/validate_hand_speed.py",
                 "src/boya_blind_grasp/warp_task.py", "src/boya_blind_grasp/finger_drive.py",
                 "src/boya_blind_grasp/finger_drive_device.py", "src/boya_blind_grasp/task.py",
                 baseline["configuration_path"]):
        source = repository_root() / name
        target = args.output / "source_at_run" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        sources[name] = sha256(source)
    records = {name: [] for name in probe.fields}
    done_records = []
    max_wrist = 0.0
    for step in range(steps):
        time = step * env.policy_dt
        action = scripted_action(env, time)
        if step == release_step and not args.no_release:
            release_mask[world] = True
            retreat[world] = env.site_position[world]
            retreat[world, 2] += 0.20
        if bool(release_mask[world]):
            action[world, :16] = env.open_pose
        if step <= release_step or args.no_release:
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
        else:
            # Continue the already captured low-level physics with the opening
            # and retreat targets held. This diagnostic has no reward, policy,
            # episode reset, or episode-clock rewrite after release.
            env.wrist_violation.zero_()
            env.physics_graph.replay()
            env.physics.mw.forward(env.physics.model, env.physics.data)
            env._check_state_and_capacity()
            done = torch.zeros(env.worlds, dtype=torch.bool, device=env.device)
        for name, value in probe.fields.items():
            records[name].append(value[:, 0].cpu().numpy().copy())
        max_wrist = max(max_wrist, float(torch.rad2deg(env.wrist_violation.max())))
        done_records.append(bool(done[world]))
        # After the release command, all worlds continue physical integration;
        # only the selected world's targets were changed. No world is reset.
        reset = done if step < release_step or args.no_release else torch.zeros_like(done)
        if bool(reset.any()) and step + 1 < steps:
            env.reset(reset, variant=variants, randomize=True)
        if (step + 1) % 12 == 0:
            print(json.dumps({"policy_step": step + 1, "time_s": time + env.policy_dt,
                              "release_active": bool(release_mask[world])}), flush=True)
    arrays = {name: np.concatenate(values) for name, values in records.items()}
    arrays["time"] = (np.arange(len(arrays["qpos"])) + 1) * env.task["physics_dt"]
    np.savez_compressed(args.output / "trajectory.npz", **arrays)
    q = arrays["qpos"][:, env.index.finger_qpos]
    v = arrays["qvel"][:, env.index.finger_dofs]
    limits = env.index.finger_limits
    over = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0)
    forces = arrays["qfrc_constraint"][:, env.index.finger_dofs]
    closure = np.max(abs(arrays["constraint_by_type"].sum(-1) - forces))
    peak_step, joint = np.unravel_index(over.argmax(), over.shape)
    samples = round(0.2 / env.task["physics_dt"])
    last = slice(-samples, None)
    mimic = max(float(np.max(abs(arrays["qpos"][:, int(env.reference.model.joint(c).qposadr[0])]
                                - arrays["qpos"][:, int(env.reference.model.joint(p).qposadr[0])])))
                for c, p in MIMIC_JOINTS)
    report = {
        "kind": "full_batch_finger_release_diagnostic", "world": world,
        "worlds": env.worlds, "variants": len(bank.variants), "configuration": config,
        "baseline_report": str(args.baseline_report), "source_sha256": sources,
        "release_active": not args.no_release, "release_time_s": release_time,
        "release_seconds": args.release_seconds,
        "command_change": "Only selected world: open fingers and command palm +0.20 m in z",
        "physical_state_clipped_or_teleported": False,
        "selected_world_reset_after_release": False if not args.no_release else None,
        "episode_end_flags_selected_world": done_records,
        "constraint_reconstruction_max_error_nm": float(closure),
        "sparse_jacobian_width_excess": int(probe.sparse_width_excess),
        "wrist_overrun_max_deg": max_wrist,
        "angle_peak": {"joint": FINGER_JOINTS[joint],
                       "time_s": float(arrays["time"][peak_step]),
                       "overrun_deg": float(np.rad2deg(over[peak_step, joint])),
                       "constraint_by_type_nm": (
                           arrays["constraint_by_type"][peak_step, joint].tolist()),
                       "qfrc_actuator_nm": float(arrays["qfrc_actuator"][peak_step,
                                                                        env.index.finger_dofs[joint]]),
                       "velocity_rad_s": float(v[peak_step, joint])},
        "last_0p2s": {
            "finger_overrun_max_deg": float(np.rad2deg(over[last].max())),
            "finger_speed_max_rad_s": float(abs(v[last]).max()),
            "minimum_contact_distances_m": np.min(arrays["contact_min_distance"][last], 0).tolist(),
            "contact_torque_max_abs_nm": float(
                abs(arrays["constraint_by_type"][last, :, 5:]).max()),
            "palm_height_change_after_release_m": float(
                arrays["palm_position"][-1, 2]
                - arrays["palm_position"][release_step * env.task["policy_steps"], 2]),
        },
        "mimic_error_max_rad": mimic,
        "constraint_types": ["equality", "dof_friction", "tendon_friction", "joint_limit",
                             "tendon_limit", "contact_frictionless", "contact_pyramidal",
                             "contact_elliptic"],
        "contact_distance_categories": ["hand_object", "hand_table", "hand_hand", "hand_other"],
        "interpretation": (
            "Engineering diagnostic only. Force components use pre-integration solver rows; "
            "qpos/qvel are post-integration. Non-release branch may reset; "
            "after release, low-level physics continues without episode resets or rewards."),
    }
    # Infinity denotes no contact generated; use JSON null for portability.
    report["last_0p2s"]["minimum_contact_distances_m"] = [
        value if np.isfinite(value) else None
        for value in report["last_0p2s"]["minimum_contact_distances_m"]
    ]
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("configuration", "episode_end_flags_selected_world")}, indent=2))


if __name__ == "__main__":
    main()
