import numpy as np
import pytest
import torch
from torch.distributions import Normal

from src.agents.models import ActorCritic, log_probability, peer_features
from src.agents.ppo_agent import PPOAgent, PPOConfig, advantages, policy_loss
from src.environment.trading_env import Feature
from src.experiment import Experiment, Training


def test_generalized_advantage_does_not_mix_markets_or_bootstrap_terminal():
    rewards = torch.tensor([[1, 3], [2, 4]], dtype=torch.float32)
    values = torch.tensor([[1.5, 2], [1, 5]], dtype=torch.float32)
    result = advantages(rewards, values, gamma=0.9, gae_lambda=1)
    torch.testing.assert_close(result + values, torch.tensor([[2.8, 6.6], [2.0, 4.0]]))


def test_squashed_density_and_saturation():
    z = torch.tensor([[0.3, -0.5], [1.0, -1.0]])
    dist = Normal(0, 1)
    reference = (dist.log_prob(z) - (1 - z.tanh() ** 2).log()).sum(-1)
    torch.testing.assert_close(log_probability(dist, z), reference)
    assert log_probability(dist, torch.tensor([[1000.0, -1000.0]])).isfinite().all()


def test_ppo_pairs_each_action_with_one_probability():
    agent = PPOAgent()
    obs = torch.randn(11, 3, len(Feature))
    latent, old = agent.sample(obs)
    logp = log_probability(agent.model.distribution(obs), latent)
    assert old.shape == (11,)
    loss, kl, fraction = policy_loss(logp, old, torch.ones_like(old), 0.2)
    assert loss.item() == -1 and kl.item() == 0 and fraction.item() == 0
    with pytest.raises(ValueError, match="one joint"):
        policy_loss(logp, old[:, None], torch.ones_like(old), 0.2)
    # Positive and negative advantages clip opposite tails.
    loss, _, _ = policy_loss(torch.log(torch.tensor([2.0, 0.1])), torch.zeros(2), torch.tensor([1, -1]), 0.2)
    assert loss.item() == pytest.approx(-0.2)


def test_ticker_permutation_only_reorders_actions():
    model = ActorCritic()
    obs = torch.randn(8, 4, 5, len(Feature))
    idx = [3, 4, 2, 0, 1]
    local, peers = obs[:, 0], peer_features(obs, 0)
    torch.testing.assert_close(model.mean(local)[:, idx], model.mean(local[:, idx]))
    torch.testing.assert_close(model.value(local, peers), model.value(local[:, idx], peers[:, idx]))
    # Peers change the critic input without changing any actor input.
    before = model.mean(local)
    obs[:, 1:] += 10
    assert not torch.allclose(peers, peer_features(obs, 0))
    torch.testing.assert_close(before, model.mean(obs[:, 0]))


def test_independent_learning_and_exact_resume(tmp_path):
    cfg = Training(markets=3, steps=5, assets=2, ppo=PPOConfig(epochs=2, minibatch=7))
    experiment = Experiment(cfg)
    before = [a.model.actor[-1].weight.detach().clone() for a in experiment.agents]
    first = experiment.train_step()
    assert np.isfinite(first["returns"]).all()
    for agent, old in zip(experiment.agents, before, strict=True):
        assert not torch.equal(agent.model.actor[-1].weight, old)
    assert first == Experiment(cfg).train_step()
    path = tmp_path / "checkpoint.pt"
    experiment.save(path)
    expected = experiment.train_step()
    loaded = Experiment.load(path)
    assert loaded.train_step() == expected
    for a, b in zip(loaded.agents, experiment.agents, strict=True):
        for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
            assert torch.equal(p, q)


def test_single_step_batch_stays_finite():
    run = Experiment(Training(markets=1, steps=1, assets=1))
    row = run.train_step()
    for entry in row["diagnostics"]:
        assert np.isfinite(list(entry.values())).all()
