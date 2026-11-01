"""Actual frozen teacher closed-loop rim test in the CPU reference environment.

The policy supplies all 16 finger targets AND score. There is no scripted hand,
forced engagement, score override, forced lift timing, or object manipulation.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from validate_rim_pinch import copy_initial

from boya_blind_grasp.learning import CPUVectorTask, load_checkpoint
from boya_blind_grasp.networks import Teacher, decode_action
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hash(policy):
    h = hashlib.sha256()
    for name, value in policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_case(job):
    torch.set_num_threads(1)
    started = time.monotonic()
    config = load_config(Path(job["config"]))
    config["prior"]["path"] = job["prior"]
    bank = ObjectBank(Path(job["data"]), config, object_ids=[job["object_id"]], scales=[1.0])
    vector = CPUVectorTask(bank, worlds=1, seed=0, evaluation=True)
    cp = load_checkpoint(Path(job["checkpoint"]), vector, require_same_assets=False)
    policy = Teacher(len(vector.index.contact_bodies)).eval().requires_grad_(False)
    policy.load_state_dict(cp["model"])
    weight_hash = model_hash(policy)
    progress = cp["progress"]
    del cp
    common = vector.envs[0]
    reset_args = dict(variant=0, randomize=False)
    if bank.support_pose_counts is not None:
        reset_args["support_pose"] = job["support_pose"]
    common.reset(**reset_args)
    out = Path(job["output"]) / f"{job['object_id']}_pose{job['support_pose']}"
    out.mkdir(parents=True)
    c = None
    if job["object_id"] != "004_sugar_box":
        cs = json.loads((Path(job["candidate_root"]) / out.name / "candidates.json").read_text())
        cs.sort(key=lambda x: (not x["geometric_candidate"], x["cost"]))
        c = {
            k: cs[0][k] for k in ("name", "palm_rotation", "object_in_palm", "geometric_candidate")
        }
    nsteps = math.ceil(common.task["evaluation_seconds"] / common.policy_dt)
    generator = torch.Generator().manual_seed(20261101 + job["case_index"])
    noise = torch.randn((nsteps, 17), generator=generator)
    results = []
    for mode in ("mean", "sample"):
        for branch in ("original", "rim"):
            env = PaperTaskEnv(bank, seed=0, evaluation=True)
            env.reset(**reset_args)
            initial_hash = copy_initial(common, env)
            original_goal = env.goal.copy()
            if branch == "rim" and c is not None:
                env.reach_rotation = np.asarray(c["palm_rotation"])
                env.reach_offset_world = env.reach_rotation @ np.asarray(c["object_in_palm"])
                env.reach_position = env.object_estimate - env.reach_offset_world
                env.lift_position = original_goal - env.reach_offset_world
                env.recovery_state["target"][0] = env.reach_position
            assert np.array_equal(env.goal, original_goal)
            assert np.array_equal(env.data.qpos, common.data.qpos)
            ah = torch.zeros((1, 1, 256))
            ch = torch.zeros_like(ah)
            observation = env.observations()
            rows = []
            metrics = dict(max_lift=0.0, max_hold=0.0, min_goal=math.inf)
            score_range = [1.0, 0.0]
            engaged = lifting = 0
            total_return = 0.0
            failure = None
            boundary_wrist = 0.0
            branch_dir = out / mode / branch
            branch_dir.mkdir(parents=True)
            mujoco.mj_saveModel(env.model, str(branch_dir / "model.mjb"), None)

            def observe(e):
                z = float(e.data.qpos[e.index.object_qpos + 2] - e.rest_height)
                metrics["max_lift"] = max(metrics["max_lift"], z)
                metrics["max_hold"] = max(metrics["max_hold"], e.hold_time)

            with torch.inference_mode():
                for tick in range(nsteps):
                    obs = torch.tensor(observation["teacher"])[None, None]
                    critic = torch.tensor(observation["critic"])[None, None]
                    mean, _, ah, ch = policy(obs, critic, ah, ch)
                    logits = mean[0, 0]
                    if mode == "sample":
                        logits = logits + noise[tick] * policy.log_std.clamp(-5, 2).exp()
                    action = decode_action(logits, vector.finger_limits)
                    sent = action.numpy().copy()
                    try:
                        observation, reward, terminated, truncated, info = env.step(
                            sent, observer=observe
                        )
                    except (FloatingPointError, RuntimeError) as error:
                        failure = str(error)
                        break
                    assert np.array_equal(action.numpy(), sent)
                    assert np.array_equal(env.goal, original_goal)
                    assert not np.any(env.data.xfrc_applied)
                    assert not np.any(
                        env.data.qfrc_applied[env.index.object_dof : env.index.object_dof + 6]
                    )
                    position = env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3]
                    distance = float(np.linalg.norm(position - original_goal))
                    metrics["min_goal"] = min(metrics["min_goal"], distance)
                    score_range = [
                        min(score_range[0], float(sent[-1])),
                        max(score_range[1], float(sent[-1])),
                    ]
                    engaged += bool(env.engaged)
                    lifting += info["phase"] == "lift"
                    total_return += reward
                    boundary_wrist = max(boundary_wrist, info["wrist_limit_violation_rad"])
                    rows.append(
                        dict(
                            time=env.elapsed,
                            qpos=env.data.qpos.copy(),
                            qvel=env.data.qvel.copy(),
                            action=sent,
                            actor_observation=obs[0, 0].numpy().copy(),
                            raw_policy_mean=mean[0, 0].numpy().copy(),
                            policy_noise=noise[tick].numpy().copy()
                            if mode == "sample"
                            else np.zeros(17, np.float32),
                            object=position.copy(),
                            phase=info["phase"],
                            engaged=env.engaged,
                            hold_time=env.hold_time,
                            success=env.success,
                        )
                    )
                    if terminated or truncated:
                        break
            assert model_hash(policy) == weight_hash
            assert all(p.grad is None and not p.requires_grad for p in policy.parameters())
            if rows:
                np.savez_compressed(
                    branch_dir / "trajectory.npz",
                    **{k: np.asarray([r[k] for r in rows]) for k in rows[0]},
                )
            result = dict(
                object_id=job["object_id"],
                support_pose=job["support_pose"],
                action_mode=mode,
                branch=branch,
                success=bool(env.success),
                failure=failure,
                maximum_object_lift_mm=metrics["max_lift"] * 1000,
                maximum_hold_seconds=metrics["max_hold"],
                minimum_goal_distance_mm=metrics["min_goal"] * 1000,
                score_range=score_range,
                engaged_fraction=engaged / max(1, len(rows)),
                lift_phase_fraction=lifting / max(1, len(rows)),
                episode_return=total_return,
                simulated_seconds=env.elapsed,
                failure_reason=int(getattr(env, "failure_reason", 0)),
                maximum_wrist_overrun_deg=float(np.rad2deg(max(0.0, boundary_wrist))),
                initial_integration_sha256=initial_hash,
                fixed_production_object_goal=original_goal.tolist(),
                fingers_and_score_from_frozen_teacher=True,
                engagement_or_lift_timing_overridden=False,
            )
            (branch_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n")
            results.append(result)
    report = dict(
        case=job,
        results=results,
        checkpoint_progress=progress,
        checkpoint_sha256=sha(job["checkpoint"]),
        candidate=c,
        frozen_network_hash_before=weight_hash,
        frozen_network_hash_after=model_hash(policy),
        driver=common.finger_drive.mode,
        pca_rank=len(common.prior.basis),
        pca_beta=common.prior.beta,
        policy_actions=17,
        fixed_goal_retained=True,
        evaluation_seconds=common.task["evaluation_seconds"],
        continuous_hold_seconds=common.task["hold_seconds"],
        goal_tolerance_m=common.task["goal_tolerance"],
        wall_seconds=time.monotonic() - started,
        backend="CPU MuJoCo reference; not a Warp throughput/performance claim",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--candidate-root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    jobs = []
    for name, config, cases in (
        (
            "single_support",
            "lift_reward_no_disturbance_formal.toml",
            [("004_sugar_box", 0), ("024_bowl", 0), ("029_plate", 0), ("030_fork", 0)],
        ),
        (
            "multistable",
            "lift_reward_multistable_formal.toml",
            [
                ("004_sugar_box", 0),
                ("024_bowl", 0),
                ("024_bowl", 1),
                ("029_plate", 0),
                ("029_plate", 1),
                ("030_fork", 0),
                ("030_fork", 1),
            ],
        ),
    ):
        out = args.root / (name + "_cpu")
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(__file__, out / "executed_source.py")
        for i, (oid, support) in enumerate(cases):
            jobs.append(
                dict(
                    name=name,
                    config=str((args.workspace / "configs" / config).resolve()),
                    checkpoint=str((args.root / (name + "_teacher.pt")).resolve()),
                    prior=str(root / "runs/prior_coverage_20261023/position_rank6.npz"),
                    data=str(root / "datasets"),
                    object_id=oid,
                    support_pose=support,
                    output=str(out.resolve()),
                    candidate_root=str(args.candidate_root.resolve()),
                    case_index=i,
                )
            )
    reports = []
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=context
    ) as pool:
        futures = {pool.submit(run_case, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            report = future.result()
            reports.append(report)
            (args.root / "cpu_report.json").write_text(
                json.dumps(dict(backend="CPU MuJoCo reference", reports=reports), indent=2) + "\n"
            )
            print(
                json.dumps(
                    dict(
                        name=report["case"]["name"],
                        object=report["case"]["object_id"],
                        support=report["case"]["support_pose"],
                        results=report["results"],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
