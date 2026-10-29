import pytest
import torch

from boya_blind_grasp.reward_statistics import RewardStatistics

TASK = dict(episode_seconds=.3, physics_dt=.1, policy_steps=1,
            coverage_weight=.05, height_weight=5., hold_weight=2.)


def observe(monitor, steps, done, coverage=(1., 2.), height=(.1, .2), hold=(0., 1.)):
    info = {k: torch.tensor(v) for k, v in
            zip(('coverage', 'height', 'hold'), (coverage, height, hold))}
    steps = torch.tensor(steps)
    dt = (3 - (steps - 1)).clamp(0, 1) * .1
    reward = dt * (.05 * info['coverage'] + 5 * info['height'] + 2 * info['hold'])
    monitor.observe(reward, info, steps, torch.tensor(done))
    return reward


def test_complete_returns_cross_updates_and_partial_resets():
    monitor = RewardStatistics(2, 'cpu', TASK)
    reward = observe(monitor, (1, 1), (False, False))
    first = monitor.drain()
    assert first['episode_return_mean'] is None
    assert first['completed_episode_return_count'] == 0
    observe(monitor, (2, 2), (True, False))
    second = monitor.drain()
    assert second['completed_episode_return_count'] == 1
    assert second['episode_return_mean'] == pytest.approx(2 * reward[0].item())
    observe(monitor, (1, 3), (False, True))
    third = monitor.drain()
    assert third['episode_return_mean'] == pytest.approx(3 * reward[1].item())
    assert sum(third['episode_reward_components_mean'].values()) == pytest.approx(
        third['episode_return_mean'])
    assert third['reward_component_sum_max_abs_error'] < 1e-6
    assert monitor.totals[0, 0].item() == pytest.approx(reward[0].item())


def test_resume_partial_episode_is_not_reported_as_complete():
    monitor = RewardStatistics(2, 'cpu', TASK, discard_initial_partial=True)
    observe(monitor, (3, 3), (True, True))
    assert monitor.drain()['completed_episode_return_count'] == 0
    reward = observe(monitor, (1, 1), (True, True))
    assert monitor.drain()['episode_return_mean'] == pytest.approx(reward.mean().item())


def test_last_reward_step_uses_remaining_time():
    task = {**TASK, 'episode_seconds': .25, 'physics_dt': .05, 'policy_steps': 2}
    monitor = RewardStatistics(2, 'cpu', task)
    info = {k: torch.ones(2) for k in ('coverage', 'height', 'hold')}
    reward = torch.full((2,), .05 * (.05 + 5. + 2.))
    monitor.observe(reward, info, torch.full((2,), 6), torch.ones(2, dtype=torch.bool))
    stats = monitor.drain()
    assert stats['episode_return_mean'] == pytest.approx(reward.mean().item())
    assert stats['reward_component_sum_max_abs_error'] < 1e-6
