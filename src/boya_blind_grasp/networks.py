"""Paper-sized networks with independent recurrent teacher actor and critic."""

import torch
from torch import nn


def mlp(input_size, output_size):
    layers = []
    for width in (256, 128, 64):
        layers.extend((nn.Linear(input_size, width), nn.ELU()))
        input_size = width
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(160, 17)

    def forward(self, history):
        """Raw action logits; use decode_action before sending physical targets."""
        return self.actor(history)


class Teacher(nn.Module):
    def __init__(self, contact_links, initial_log_std=-0.5):
        super().__init__()
        # Separate recurrent actor and asymmetric critic, as described in the paper.
        self.actor_gru = nn.GRU(contact_links + 3 + 16, 256, batch_first=True)
        self.critic_gru = nn.GRU(contact_links + 3 + 16 + 6, 256, batch_first=True)
        self.actor = mlp(256, 17)
        self.critic = mlp(256, 1)
        # Distribution family/scaling are unpublished implementation choices.
        self.log_std = nn.Parameter(torch.full((17,), float(initial_log_std)))

    def forward(self, actor_obs, critic_obs, actor_hidden=None, critic_hidden=None):
        actor, actor_hidden = self.actor_gru(actor_obs, actor_hidden)
        critic, critic_hidden = self.critic_gru(critic_obs, critic_hidden)
        return self.actor(actor), self.critic(critic), actor_hidden, critic_hidden

    def masked_sequence(self, actor_obs, critic_obs, starts, actor_hidden, critic_hidden):
        actions, values = [], []
        for time in range(actor_obs.shape[1]):
            keep = (~starts[:, time]).to(actor_obs.dtype)[None, :, None]
            actor_hidden = actor_hidden * keep
            critic_hidden = critic_hidden * keep
            action, value, actor_hidden, critic_hidden = self(
                actor_obs[:, time : time + 1],
                critic_obs[:, time : time + 1],
                actor_hidden,
                critic_hidden,
            )
            actions.append(action)
            values.append(value)
        return torch.cat(actions, 1), torch.cat(values, 1), actor_hidden, critic_hidden

    def distribution(self, mean):
        return torch.distributions.Normal(
            mean, self.log_std.clamp(-5, 2).exp(), validate_args=False
        )


def decode_action(raw, limits):
    """Engineering choice: bounded targets and sigmoid score; paper omits scaling."""
    limits = torch.as_tensor(limits, dtype=raw.dtype, device=raw.device)
    finger = limits[:, 0] + (torch.tanh(raw[..., :16]) + 1) * 0.5 * (limits[:, 1] - limits[:, 0])
    return torch.cat((finger, torch.sigmoid(raw[..., 16:])), dim=-1)


def distillation_loss(student_action, teacher_action):
    """Supervise all physical action dimensions, including the grasp score."""
    return torch.mean((student_action - teacher_action.detach()) ** 2)
