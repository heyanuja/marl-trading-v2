"""Causal inputs, policy training, timing and replay invariants."""

import numpy as np
import pytest
import torch

from src.agents.regime import RegimeFilter, order_filter
from src.environment.market import Tape, synthetic_tape
from src.environment.trading_env import Feature
from src.experiment import Experiment, Training
from src.league import REGIME, Challenger, LeagueConfig, Match, inventory_baseline


def test_persistent_signal_and_latency_choose_the_right_sign():
    model = RegimeFilter(2, 3)
    for t in range(20):
        model.update(np.array([[1.0] * 3, [float((-1) ** (t + 1))] * 3]))
    assert model.probabilities[0, 2] > 0.90
    assert model.probabilities[1, 0] > 0.90
    np.testing.assert_allclose(model.probabilities.sum(axis=-1), 1)
    assert model.forecast[0, 0] > 0 and model.forecast[1, 0] < 0
    inputs = model.features(np.zeros((2, 3, len(Feature))), np.zeros((2, 3)), delay=1)
    assert (inputs[..., -1] > 0).all()


def test_gate_honors_weak_signals_and_costs():
    commands = np.linspace(-1, 1, 41)
    normal = order_filter(commands, 0.2, 4)
    assert np.all(np.abs(order_filter(commands, 0.8, 4)) <= np.abs(normal) + 1e-12)
    assert np.all(np.abs(order_filter(commands, 0.2, 10)) <= np.abs(normal) + 1e-12)
    assert normal[20] == 0 and normal[0] == -1 and normal[-1] == 1
    np.testing.assert_allclose(normal, -normal[::-1], atol=1e-15)


def test_delayed_command_fills_one_step_later_and_last_expires():
    opponents = Experiment(Training()).agents
    tape = Tape(np.array([100, 200, 100], dtype=float).reshape(3, 1, 1), np.ones((2, 1, 1)))
    match = Match(tape, delay=1)
    _, info = match.advance(opponents, np.ones((1, 1)))
    assert not info["notional"].any()
    assert match.book.wealth[0, REGIME] == 15_000
    assert match.inputs()[0, 0, -2] == 1
    _, info = match.advance(opponents, -np.ones((1, 1)))
    assert info["notional"][0, REGIME, 0] == pytest.approx(2250)
    assert match.book.wealth[0, REGIME] == pytest.approx(10_000 - 1125 - info["cost"][0, REGIME])
    with pytest.raises(RuntimeError):
        match.advance(opponents, np.zeros((1, 1)))


def test_observations_do_not_reveal_future_or_scenario():
    opponents = Experiment(Training()).agents
    tapes = [synthetic_tape(417, 16, 3, 4, "shock", event=e) for e in ("crash", "rally")]
    books = [Match(t, delay=1) for t in tapes]
    for _ in range(tapes[0].event_steps.min()):
        np.testing.assert_array_equal(books[0].inputs(), books[1].inputs())
        for book in books:
            book.advance(opponents, np.full((3, 4), -0.6))
    assert not np.array_equal(books[0].inputs(), books[1].inputs())


def test_baseline_uses_only_pre_order_inventory_and_public_price_moves():
    prices = 100 * np.exp(np.array([0, 0.01, 0.03])).reshape(3, 1, 1)
    obs = torch.zeros(2, 1, 1, len(Feature))
    obs[..., Feature.WEIGHT] = torch.tensor([0.5, 0.25]).view(2, 1, 1)
    expected = torch.tensor([[1.0], [0.5]])
    torch.testing.assert_close(inventory_baseline(obs, prices, decay=0.5), expected)


@pytest.mark.parametrize("credit", [0.0, 0.9])
def test_ppo_resumes_exactly_and_opponents_stay_frozen(tmp_path, credit):
    config = LeagueConfig(seed=7, markets=4, steps=6, assets=3, credit=credit)
    run = Challenger(config)
    old = [a.model.actor[-1].weight.detach().clone() for a in run.reference.agents]
    before = run.agent.model.actor[-1].weight.detach().clone()
    row = run.train_step()
    assert np.isfinite(row["returns"]).all()
    assert not torch.equal(before, run.agent.model.actor[-1].weight)
    for policy, weight in zip(run.reference.agents, old, strict=True):
        assert torch.equal(policy.model.actor[-1].weight, weight)
    path = tmp_path / "new.pt"
    run.save(path)
    expected = run.train_step()
    restored = Challenger.load(path)
    assert restored.train_step() == expected
    for p, q in zip(run.agent.model.parameters(), restored.agent.model.parameters(), strict=True):
        assert torch.equal(p, q)
