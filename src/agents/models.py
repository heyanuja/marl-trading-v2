"""Decentralized, permutation-equivariant actors and centralized critics."""

import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from src.environment.trading_env import Feature

BASE_INPUTS = len(Feature)


def layer(n_in, n_out, gain=2**0.5):
    module = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(module.weight, gain)
    nn.init.zeros_(module.bias)
    return module


def peer_features(obs, seat):
    """Other portfolios are privileged information, only available to the critic."""
    others = obs[:, [j for j in range(obs.shape[1]) if j != seat]]
    return others[..., [Feature.WEIGHT, Feature.CASH, Feature.LAST_FILL]].mean(dim=1)


def log_probability(dist, latent):
    """Joint density of tanh(latent), stable even when tanh rounds to ±1."""
    log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (dist.log_prob(latent) - log_jacobian).sum(dim=-1)


class ActorCritic(nn.Module):
    """Pool across assets without attaching a learned identity to any ticker."""

    def __init__(self, hidden=32, prior_scale=2.0, *, inputs=BASE_INPUTS, prior_index=Feature.FORECAST):
        super().__init__()
        self.prior_scale = prior_scale
        self.prior_index = prior_index
        self.encode = nn.Sequential(layer(inputs, hidden), nn.Tanh())
        self.actor = nn.Sequential(layer(2 * hidden, hidden), nn.Tanh(), layer(hidden, 1, gain=0.01))
        self.log_std = nn.Parameter(torch.tensor(-0.8))
        self.critic_encode = nn.Sequential(layer(inputs + 3, hidden), nn.Tanh())
        self.critic = nn.Sequential(layer(hidden, hidden), nn.Tanh(), layer(hidden, 1, gain=1.0))

    def mean(self, obs):
        features = self.encode(obs)
        context = features.mean(dim=-2, keepdim=True).expand_as(features)
        adjustment = self.actor(torch.cat((features, context), dim=-1)).squeeze(-1)
        return self.prior_scale * obs[..., self.prior_index] + adjustment

    def distribution(self, obs):
        return Normal(self.mean(obs), self.log_std.clamp(-3, 0.5).exp(), validate_args=False)

    def value(self, obs, peers):
        encoded = self.critic_encode(torch.cat((obs, peers), dim=-1))
        return self.critic(encoded.mean(dim=-2)).squeeze(-1)
