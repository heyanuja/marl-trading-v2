"""Finite-horizon PPO. Each seat owns its actor, critic and optimizer."""

from dataclasses import dataclass

import torch
from torch import nn

from .models import ActorCritic, log_probability


@dataclass(frozen=True)
class PPOConfig:
    prior_scale: float = 2.0
    learning_rate: float = 0.001
    gamma: float = 0.99
    gae_lambda: float = 0.85
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 512
    entropy: float = 0.003
    target_kl: float = 0.02
    grad_norm: float = 0.5

    def __post_init__(self):
        if min(self.epochs, self.minibatch) < 1 or self.learning_rate <= 0:
            raise ValueError("Positive learning rate, epochs and minibatch size required")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Discount and GAE lambda must lie in [0, 1]")


DEFAULT_PPO = PPOConfig()


def advantages(rewards, values, gamma, gae_lambda):
    """GAE on [time, market] for complete episodes ending at the same step."""
    if rewards.ndim != 2 or rewards.shape != values.shape:
        raise ValueError("Expected aligned [time, market] rewards and values")
    result = torch.empty_like(rewards)
    tail = next_value = 0.0
    for t in reversed(range(len(values))):
        delta = rewards[t] + gamma * next_value - values[t]
        tail = delta + gamma * gae_lambda * tail
        result[t] = tail
        next_value = values[t]
    return result


def policy_loss(logp, old_logp, advantage, clip):
    if logp.ndim != 1 or logp.shape != old_logp.shape or logp.shape != advantage.shape:
        raise ValueError("PPO needs exactly one joint log probability and advantage per sample")
    change = logp - old_logp
    ratio = change.exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    with torch.no_grad():
        kl = (ratio - 1 - change).mean()
        clipped_fraction = (ratio != clipped).float().mean()
    return loss, kl, clipped_fraction


class PPOAgent:
    def __init__(self, config=DEFAULT_PPO, *, model=None):
        self.config = config
        self.model = model if model is not None else ActorCritic(prior_scale=config.prior_scale)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, eps=1e-5)

    @torch.no_grad()
    def sample(self, obs):
        dist = self.model.distribution(obs)
        latent = dist.sample()
        return latent, log_probability(dist, latent)

    @torch.no_grad()
    def act(self, obs):
        return self.model.mean(obs).tanh()

    def update(self, obs, peers, latent, old_logp, reward, *, baseline=None):
        cfg = self.config
        with torch.no_grad():
            values = self.model.value(obs, peers)
            adv = advantages(reward, values, cfg.gamma, cfg.gae_lambda)
            target = values + adv
            if baseline is not None:
                if baseline.shape != adv.shape:
                    raise ValueError("Align the action-independent baseline with each transition")
                adv = adv - baseline
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        data = [x.flatten(0, 1) for x in (obs, peers, latent, old_logp, adv, target)]
        stats = []
        for _ in range(cfg.epochs):
            order = torch.randperm(len(data[0]))
            for idx in order.split(cfg.minibatch):
                local, context, z, previous, advantage, returns = (x[idx] for x in data)
                dist = self.model.distribution(local)
                logp = log_probability(dist, z)
                actor, kl, clipped = policy_loss(logp, previous, advantage, cfg.clip)
                if kl > cfg.target_kl and stats:
                    return self._summary(stats)
                critic = 0.5 * (self.model.value(local, context) - returns).square().mean()
                entropy = -log_probability(dist, dist.rsample()).mean()
                loss = actor + critic * 0.5 - entropy * cfg.entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                stats.append(torch.stack((actor, critic, entropy, kl, clipped)).detach())
        return self._summary(stats)

    @staticmethod
    def _summary(stats):
        names = ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction")
        return dict(zip(names, torch.stack(stats).mean(0).tolist(), strict=True))
