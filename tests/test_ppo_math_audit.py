"""Independent numeric PPO checks; scripted transitions avoid physics ambiguity."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from boya_blind_grasp.learning import TeacherPPO, _sequences, generalized_advantage
from boya_blind_grasp.networks import decode_action


class ScriptedEpisodes:
    """Mixed true termination/time limits with observable episode identities."""

    def __init__(self):
        from boya_blind_grasp.task import load_config

        root = Path(__file__).resolve().parents[1]
        self.config = load_config(root / 'configs/lift_reward_no_disturbance_formal.toml')
        self.config['ppo'].update(rollout_steps=32, sequence_length=8, epochs=1,
                                  minibatch_worlds=64)
        self.worlds, self.device = 4, torch.device('cpu')
        self.index = SimpleNamespace(contact_bodies=tuple(range(21)))
        self.bank = SimpleNamespace(metadata={})
        self.prior = None
        self.finger_limits = torch.tensor([[-1., 1.]] * 16)
        self.age = torch.zeros(4, dtype=torch.long)
        self.serial = torch.zeros(4, dtype=torch.long)
        self.lengths = torch.tensor([3, 4, 7, 9])
        self.trace = []

    def observations(self):
        world = torch.arange(4, dtype=torch.float32)[:, None]
        feature = torch.arange(40, dtype=torch.float32)[None, :]
        actor = torch.sin(feature * .13 + self.age[:, None] * .17
                          + self.serial[:, None] * .19 + world * .23)
        extra = torch.stack((self.age.float(), self.serial.float()), -1).repeat(1, 3) * .1
        return {'teacher': actor, 'critic': torch.cat((actor, extra), -1),
                'student': torch.zeros(4, 160)}

    def reset(self, mask=None):
        mask = torch.ones(4, dtype=torch.bool) if mask is None else mask
        self.age[mask] = 0
        self.serial[mask] += 1
        return self.observations()

    def step(self, action):
        before = self.observations()
        self.age += 1
        ended = self.age == self.lengths
        terminal_kind = torch.tensor([False, True, True, False])
        terminated, truncated = ended & terminal_kind, ended & ~terminal_kind
        following = self.observations()
        reward = action[:, 0] * .03 + self.age.float() * .02 + self.serial.float() * .1
        self.trace.append({'before': copy.deepcopy(before), 'following': copy.deepcopy(following),
                           'action': action.clone(), 'done': ended.clone(),
                           'terminated': terminated.clone(), 'reward': reward.clone()})
        info = {'success': torch.zeros(4, dtype=torch.bool)}
        return following, reward, terminated, truncated, info


@pytest.fixture
def scripted():
    torch.set_num_threads(2)
    return TeacherPPO(ScriptedEpisodes(), allow_no_prior=True, seed=123)


def independent_gae(reward, value, following, terminated, done, gamma, lam):
    """Explicit finite sum per start index, unlike reverse carry implementation."""
    expected = torch.zeros_like(reward)
    for world in range(reward.shape[1]):
        for start in range(reward.shape[0]):
            discount = 1.
            for end in range(start, reward.shape[0]):
                next_v = 0. if terminated[end, world] else float(following[end, world])
                delta = float(reward[end, world]) + gamma * next_v - float(value[end, world])
                expected[start, world] += discount * delta
                if done[end, world]:
                    break
                discount *= gamma * lam
    return expected


@pytest.mark.parametrize('gamma,lam', [(0., 0.), (.9, .95), (.99, 1.), (1., 1.)])
def test_gae_matches_explicit_finite_sum_with_mixed_endings(gamma, lam):
    g = torch.Generator().manual_seed(55)
    reward, value, following = [torch.randn(13, 4, generator=g, dtype=torch.float64)
                                for _ in range(3)]
    terminated = torch.zeros(13, 4, dtype=torch.bool)
    done = torch.zeros_like(terminated)
    done[[2, 5, 9], 0] = True
    terminated[[2, 9], 0] = True
    done[[3, 7, 11], 1] = terminated[[3, 7, 11], 1] = True
    done[4, 2] = True
    actual, returns = generalized_advantage(reward, value, following, terminated, done, gamma, lam)
    expected = independent_gae(reward, value, following, terminated, done, gamma, lam)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(returns, expected + value, rtol=1e-12, atol=1e-12)


def test_sequence_layout_keeps_time_world_feature_alignment():
    source = torch.arange(32 * 4 * 3).reshape(32, 4, 3)
    actual = _sequences(source, 8)
    for block in range(4):
        for world in range(4):
            assert torch.equal(actual[block * 4 + world], source[block * 8:(block + 1) * 8, world])


def test_unchanged_recurrent_policy_replays_action_density_and_value(scripted):
    rollout = scripted.collect()
    chunks = {k: _sequences(v, 8) for k, v in rollout.items()}
    with torch.no_grad():
        mean, value, _, _ = scripted.teacher.masked_sequence(
            chunks['actor'], chunks['critic'], chunks['starts'],
            chunks['actor_hidden'][:, 0][None], chunks['critic_hidden'][:, 0][None])
        logp = scripted.teacher.distribution(mean).log_prob(chunks['action']).sum(-1)
    torch.testing.assert_close(logp, chunks['log_prob'], rtol=2e-6, atol=1e-5)
    torch.testing.assert_close((logp - chunks['log_prob']).exp(), torch.ones_like(logp),
                               rtol=0., atol=1.1e-5)
    torch.testing.assert_close(value[..., 0], chunks['value'], rtol=2e-6, atol=1e-6)
    for t, trace in enumerate(scripted.env.trace):
        torch.testing.assert_close(trace['action'], decode_action(rollout['action'][t],
                                                                  scripted.env.finger_limits))
    assert torch.equal(rollout['starts'][1:], rollout['done'][:-1])


def test_bootstrap_uses_terminal_observation_and_correct_episode_critic_history(scripted):
    rollout = scripted.collect()
    history = [[] for _ in range(4)]
    with torch.no_grad():
        for t, trace in enumerate(scripted.env.trace):
            for world in range(4):
                history[world].append(trace['before']['critic'][world])
                full_prefix = torch.stack(history[world])[None]
                feature, state = scripted.teacher.critic_gru(full_prefix)
                expected_value = scripted.teacher.critic(feature)[0, -1, 0]
                # Compute next value by replaying complete episode prefix plus its real next obs.
                extended = torch.cat((full_prefix,
                                      trace['following']['critic'][world][None, None]), dim=1)
                extended_features, _ = scripted.teacher.critic_gru(extended)
                expected_next = scripted.teacher.critic(extended_features)[0, -1, 0]
                torch.testing.assert_close(rollout['value'][t, world], expected_value,
                                           rtol=2e-6, atol=1e-6)
                torch.testing.assert_close(rollout['next_value'][t, world], expected_next,
                                           rtol=2e-6, atol=1e-6)
                if trace['done'][world]:
                    history[world] = []
    assert int((rollout['done'] & ~rollout['terminated']).sum()) > 0
    assert int(rollout['terminated'].sum()) > 0
    expected = independent_gae(rollout['reward'].double(), rollout['value'].double(),
                               rollout['next_value'].double(), rollout['terminated'],
                               rollout['done'], .99, .95)
    torch.testing.assert_close(rollout['returns'].double(), expected + rollout['value'].double(),
                               rtol=2e-6, atol=1e-6)
    for world in range(4):
        if rollout['done'][-1, world]:
            assert not scripted.actor_hidden[:, world].count_nonzero()
            assert not scripted.critic_hidden[:, world].count_nonzero()


def test_loss_and_one_adam_step_match_independent_full_sequence_objective(scripted):
    scripted.config['sequence_length'] = 32
    rollout = scripted.collect()
    # Exercise both signs and clipped/unclipped ratio branches, independent of on-policy equality.
    offset = .7 * torch.sin(torch.arange(128, dtype=torch.float32).reshape(32, 4))
    rollout['log_prob'] += offset
    reference = copy.deepcopy(scripted.teacher)
    optimizer = torch.optim.Adam(reference.parameters(), lr=scripted.config['learning_rate'])
    # Match reduction order, since Adam magnifies rounding near zero gradients.
    rng_before_permutation = torch.get_rng_state()
    order = torch.randperm(4)
    actor, critic, starts = [rollout[k].transpose(0, 1)[order]
                             for k in ('actor', 'critic', 'starts')]
    mean, value, _, _ = reference.masked_sequence(actor, critic, starts,
                                                  rollout['actor_hidden'][0][order][None],
                                                  rollout['critic_hidden'][0][order][None])
    distribution = reference.distribution(mean)
    new_lp = distribution.log_prob(rollout['action'].transpose(0, 1)[order]).sum(-1)
    ratio = (new_lp - rollout['log_prob'].T[order]).exp()
    advantages = rollout['advantage'].T[order]
    direct = ratio * advantages
    clipped = ratio.clamp(.8, 1.2) * advantages
    # Piecewise scalar oracle rather than the implementation's torch.minimum surrogate.
    terms = torch.stack([a if float(a.detach()) <= float(b.detach()) else b
                         for a, b in zip(direct.flatten(), clipped.flatten())])
    policy_loss = -terms.mean()
    value_loss = torch.mean((value[..., 0] - rollout['returns'].T[order]) ** 2)
    entropy = distribution.entropy().sum(-1).mean()
    loss = policy_loss + .5 * value_loss - .001 * entropy
    loss.backward()
    gradient_norm = torch.sqrt(sum(p.grad.square().sum() for p in reference.parameters()
                                    if p.grad is not None))
    scale = min(1., 1. / (float(gradient_norm) + 1e-6))
    for p in reference.parameters():
        if p.grad is not None:
            p.grad.mul_(scale)
    optimizer.step()
    torch.set_rng_state(rng_before_permutation)
    actual = scripted.update(rollout)
    for key, expected in [('policy_loss', policy_loss), ('value_loss', value_loss),
                           ('entropy', entropy), ('gradient_norm', gradient_norm)]:
        assert actual[key] == pytest.approx(float(expected.detach()), rel=3e-5, abs=2e-6)
    for expected, actual_param in zip(reference.parameters(), scripted.teacher.parameters()):
        torch.testing.assert_close(actual_param, expected, rtol=3e-5, atol=3e-7)
