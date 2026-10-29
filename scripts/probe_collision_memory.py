"""Stress the actual full object bank and bounded scratch reuse without PPO."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import warp as wp

from boya_blind_grasp.collision_scratch import scratch_report
from boya_blind_grasp.robot import repository_root
from boya_blind_grasp.task import ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=160)
    p.add_argument('--worlds', type=int, default=4096)
    args = p.parse_args()
    assert os.environ.get('BOYA_COLLISION_SCRATCH') == '1'
    args.output.mkdir(parents=True, exist_ok=False)
    root = repository_root()
    config = load_config(args.config)
    config['prior']['path'] = str(root / 'runs/prior_coverage_20261023/position_rank6.npz')
    bank = ObjectBank(root / 'datasets', config)
    env = WarpTask(bank, worlds=args.worlds, seed=173, prepared_reset_worlds=args.worlds)
    started = time.monotonic()
    samples = []

    def sample(stage, step):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        reports = [scratch_report(data) for data in
                   [env.physics.data, env._prepared_reset.source.physics.data]]
        row = {'stage': stage, 'step': step, 'wall_seconds': time.monotonic() - started,
               'free_bytes': free, 'total_bytes': total,
               'warp_pool_used': wp.get_mempool_used_mem_current(),
               'torch_reserved': torch.cuda.memory_reserved(),
               'scratch': reports}
        samples.append(row)
        (args.output / 'memory.json').write_text(json.dumps(samples, indent=2))
        print(json.dumps({k: v for k, v in row.items() if k != 'scratch'}), flush=True)

    env.reset()
    sample('strict_reset', 0)
    initial = [scratch_report(data) for data in
               [env.physics.data, env._prepared_reset.source.physics.data]]
    action = torch.zeros((args.worlds, 17), device=env.device)
    action[:, :16] = env.finger_limits[:, 1]
    action[:, -1] = .8
    hand_contacts = 0
    for i in range(args.steps):
        _, reward, terminated, truncated, info = env.step(action)
        if not (torch.isfinite(env.qpos).all() and torch.isfinite(env.qvel).all()
                and torch.isfinite(reward).all()):
            raise FloatingPointError('Non-finite stress trajectory')
        hand_contacts += int((info['coverage'] > 0).sum())
        if env.wrist_violation.max() > 1e-7:
            raise RuntimeError('Wrist overrun in stress trajectory')
        done = terminated | truncated
        if done.any():
            env.reset(done)
        if (i + 1) % 16 == 0:
            sample('policy_steps', i + 1)
    for data, before in zip([env.physics.data, env._prepared_reset.source.physics.data], initial):
        assert scratch_report(data) == before, 'Scratch capacity or addresses grew'
    sample('finished', args.steps)
    result = {'worlds': args.worlds, 'variants': len(bank.variants),
              'policy_steps': args.steps, 'transitions': args.worlds * args.steps,
              'hand_contact_world_boundaries': hand_contacts,
              'finite': True, 'wrist_overrun_deg': 0.,
              'scratch_capacity_and_addresses_unchanged': True,
              'memory_samples': len(samples), 'wall_seconds': time.monotonic() - started}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
