"""Observe complete episode returns without changing rewards or PPO inputs."""

import torch


class RewardStatistics:
    def __init__(self, worlds, device, task, *, discard_initial_partial=False):
        self.task = task
        self.totals = torch.zeros((worlds, 4), device=device, dtype=torch.float64)
        self.valid = torch.full((worlds,), not discard_initial_partial,
                                device=device, dtype=torch.bool)
        self.completed = []
        self.component_means = []
        self.component_errors = []

    def observe(self, reward, info, physics_steps, done):
        # Match the environment's shortened final reward interval exactly.
        t = self.task
        remaining = round(t['episode_seconds'] / t['physics_dt']) - (
            physics_steps - t['policy_steps'])
        dt = remaining.clamp(0, t['policy_steps']) * t['physics_dt']
        components = torch.stack((
            dt * t['coverage_weight'] * info['coverage'],
            dt * t['height_weight'] * info['height'],
            dt * t['hold_weight'] * info['hold'],
        ), -1)
        self.component_means.append(components.mean(0))
        self.component_errors.append((components.sum(-1) - reward).abs().max())
        self.totals += torch.cat((reward[:, None], components), -1).double()
        self.completed.append(self.totals[done & self.valid].clone())
        self.totals.masked_fill_(done[:, None], 0.)
        self.valid |= done

    def drain(self):
        """Drain completed episodes, keeping unfinished totals across PPO updates."""
        rows = torch.cat(self.completed)
        means = torch.stack(self.component_means).mean(0).cpu().tolist()
        error = float(torch.stack(self.component_errors).max())
        count = len(rows)
        result = {
            'completed_episode_return_count': count,
            'episode_return_mean': None,
            'episode_return_std': None,
            'episode_return_min': None,
            'episode_return_max': None,
            'episode_reward_components_mean': {},
            'rollout_reward_components_mean': dict(zip(('coverage', 'height', 'hold'), means)),
            'reward_component_sum_max_abs_error': error,
        }
        if count:
            stats = torch.cat((rows.mean(0), rows[:, 0].std(unbiased=False)[None],
                               rows[:, 0].min()[None], rows[:, 0].max()[None])).cpu().tolist()
            result.update(episode_return_mean=stats[0], episode_return_std=stats[4],
                          episode_return_min=stats[5], episode_return_max=stats[6],
                          episode_reward_components_mean=dict(
                              zip(('coverage', 'height', 'hold'), stats[1:4])))
        self.completed.clear()
        self.component_means.clear()
        self.component_errors.clear()
        return result
