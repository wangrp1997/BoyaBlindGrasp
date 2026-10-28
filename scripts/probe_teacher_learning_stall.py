"""Paired score intervention after a frozen teacher's shared reaching prefix.

Diagnostic only: no PPO, extra reward, parameter change, geometry input, object
trajectory control, or training run. Both suffixes restore the same complete task
state, RNG and policy memory. Finger outputs remain closed-loop teacher outputs.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.diagnostics import TaskSnapshot, task_arrays
from boya_blind_grasp.learning import load_checkpoint
from boya_blind_grasp.networks import Teacher, decode_action
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('datasets'))
    parser.add_argument('--objects', nargs='+', default=[
        '004_sugar_box', '006_mustard_bottle', '013_apple', '025_mug'])
    parser.add_argument('--prefix-seconds', type=float, default=6.)
    parser.add_argument('--suffix-seconds', type=float, default=6.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.prefix_seconds, args.suffix_seconds) <= 0 or args.output.exists():
        parser.error('Positive durations and a new output directory required')
    args.output.mkdir(parents=True)
    shutil.copy2(__file__, args.output / 'script_at_run.py')
    torch.set_num_threads(2)
    started = time.monotonic()
    config = load_config(args.config)
    config['prior']['path'] = str(args.prior.resolve())
    bank = ObjectBank(args.data_root, config, object_ids=args.objects, scales=[1.])
    env = WarpTask(bank, worlds=len(bank.variants), evaluation=True)
    checkpoint = load_checkpoint(args.checkpoint, env, require_same_assets=False)
    if checkpoint['kind'] != 'teacher':
        raise ValueError('A frozen teacher is required')
    policy = Teacher(len(env.index.contact_bodies)).to(env.device).eval()
    policy.load_state_dict(checkpoint['model'])
    env.reset(variant=torch.arange(env.worlds, device=env.device), randomize=False)
    prefix_steps = math.ceil(args.prefix_seconds / env.policy_dt)
    suffix_steps = math.ceil(args.suffix_seconds / env.policy_dt)
    if (prefix_steps + suffix_steps) * env.policy_dt > config['task']['evaluation_seconds']:
        raise ValueError('Diagnostic must fit within the unchanged evaluation horizon')
    columns = ['elapsed', 'score_predicted', 'score_sent', 'coverage', 'height', 'hold',
               'reward', 'phase_lift', 'engaged', 'success', 'object_to_goal_m',
               'palm_z', 'hold_seconds', 'failure_reason']
    report = {
        'kind': 'paired_frozen_teacher_score_intervention_not_training',
        'configuration_sha256': sha256(args.config), 'checkpoint_sha256': sha256(args.checkpoint),
        'prior_sha256': sha256(args.prior), 'script_sha256': sha256(__file__),
        'checkpoint_progress': checkpoint['progress'], 'configuration': config,
        'nominal_worlds': [{'object_id': v.object_id, 'scale': v.scale} for v in bank.variants],
        'training_parameters_changed': False, 'external_disturbance': False,
        'diagnostic_scope': (
            'Four nominal objects; deterministic actions; not a success-rate estimate'),
        'prefix_seconds': prefix_steps * env.policy_dt,
        'suffix_seconds': suffix_steps * env.policy_dt,
        'branches': {},
    }
    ah = torch.zeros((1, env.worlds, 256), device=env.device)
    ch = torch.zeros_like(ah)
    observation = env.observations()

    def advance(override=None):
        nonlocal ah, ch, observation
        raw, _, ah, ch = policy(observation['teacher'][:, None], observation['critic'][:, None],
                               ah, ch)
        action = decode_action(raw[:, 0], env.finger_limits)
        predicted = action[:, -1].clone()
        if override is not None:
            action[:, -1] = override
        observation, reward, terminated, truncated, info = env.step(action)
        expected = env.policy_dt * sum(
            info[key] * env.task[key + '_weight'] for key in ('coverage', 'height', 'hold'))
        torch.testing.assert_close(reward, expected, atol=2e-7, rtol=2e-6)
        row = torch.stack([
            env.elapsed, predicted, action[:, -1], info['coverage'], info['height'], info['hold'],
            reward, env.phase.float(), env.engaged.float(), env.success.float(),
            torch.linalg.vector_norm(env.object_position - env.goal, dim=-1),
            env.site_position[:, 2], env.hold_time, info['failure_reason'].float(),
        ], -1).cpu().numpy()
        return row, env.qpos.cpu().numpy().copy(), action.cpu().numpy().copy(), bool(
            (terminated | truncated).any())

    with torch.inference_mode():
        prefix = []
        for _ in range(prefix_steps):
            row, _, _, done = advance()
            prefix.append(row)
            if done:
                raise RuntimeError(
                    'Shared prefix terminated; select a separate diagnostic instance')
        snapshot = TaskSnapshot.capture(env)
        snapshot.save(args.output / 'intervention_state.npz')
        initial_ah, initial_ch = ah.clone(), ch.clone()
        np.savez_compressed(args.output / 'prefix.npz', trace=prefix, columns=columns)
        for mode, score in [('natural_score', None), ('score_one_after_contact', 1.)]:
            snapshot.restore(env)
            for key in ('data.qpos', 'data.qvel', 'task.phase', 'task.engaged'):
                torch.testing.assert_close(
                    task_arrays(env)[key], snapshot.values[key], atol=0, rtol=0)
            assert torch.equal(env.generator.get_state(), snapshot.generator)
            ah, ch = initial_ah.clone(), initial_ch.clone()
            observation = env.observations()
            records, positions, actions = [], [], []
            for step in range(suffix_steps):
                row, qpos, action, done = advance(score)
                records.append(row)
                positions.append(qpos)
                actions.append(action)
                if (step + 1) % 24 == 0:
                    print(json.dumps({'branch': mode, 'steps': step + 1}), flush=True)
                if done:
                    break
            trace = np.asarray(records)
            np.savez_compressed(args.output / f'{mode}.npz', trace=trace, columns=columns,
                                qpos=positions, action=actions)
            worlds = []
            for world, variant in enumerate(bank.variants):
                series = dict(zip(columns, trace[:, world].T))
                worlds.append({
                    'object_id': variant.object_id, 'scale': variant.scale,
                    'suffix_steps': len(trace),
                    'score_predicted_range': [float(series['score_predicted'].min()),
                                              float(series['score_predicted'].max())],
                    'lift_phase_fraction': float(series['phase_lift'].mean()),
                    'max_object_lift_m': float((
                        np.asarray(positions)[:, world, env.index.object_qpos + 2]
                        - float(env.rest_height[world])).max()),
                    'max_capped_height_reward_m': float(series['height'].max()),
                    'max_coverage': float(series['coverage'].max()),
                    'coverage_return': float(series['coverage'].sum() * env.policy_dt
                                             * env.task['coverage_weight']),
                    'height_return': float(series['height'].sum() * env.policy_dt
                                           * env.task['height_weight']),
                    'hold_return': float(series['hold'].sum() * env.policy_dt
                                         * env.task['hold_weight']),
                    'suffix_return': float(series['reward'].sum()),
                    'hold_seconds_max': float(series['hold_seconds'].max()),
                    'palm_z_start_end': [float(series['palm_z'][0]), float(series['palm_z'][-1])],
                    'minimum_object_to_goal_m': float(series['object_to_goal_m'].min()),
                    'success': bool(series['success'].any()),
                    'failure_reason': int(series['failure_reason'][-1]),
                })
            report['branches'][mode] = worlds
            report['wall_seconds'] = time.monotonic() - started
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'branch': mode, 'worlds': worlds}), flush=True)
    print(json.dumps({'output': str(args.output), 'seconds': time.monotonic() - started}))


if __name__ == '__main__':
    main()
