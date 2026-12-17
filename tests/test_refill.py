"""A path cannot use tomorrow's order flow or future prices when setting depth or forecasts."""

import itertools
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.agents.regime import RegimeFilter
from src.environment.crossing import CrossingMarket
from src.environment.market import SCENARIOS, Tape, synthetic_tape
from src.environment.trading_env import STANDARD, Feature, MarketBatch
from src.league import Challenger, Match
from src.refill import ARMS, CONDITIONS, METRICS, configuration, estimate, evaluate, summarize


def flat_tape():
    return Tape(np.full((8, 2, 3), 100.0), np.ones((7, 2, 3)))


def test_external_usage_exhausts_one_asset_and_partially_recovers():
    book = CrossingMarket(flat_tape(), 7, refill=0.25)
    full = book.depth.copy()
    orders = np.zeros(book.shape)
    orders[0, :, 0] = 1
    orders[1, :2, 1] = (1, -1)
    obs, _, _, info = book.step(orders)
    assert info["notional"][0, :, 0].sum() == pytest.approx(full[0, 0, 0])
    assert info["crossed"][1, 0, 1] > 0
    np.testing.assert_allclose(book.available[:, 0], [[0.25, 1, 1], [1, 1, 1]])
    np.testing.assert_allclose(obs[0, :, 0, Feature.DEPTH], 0.25 * STANDARD.depth)
    for k in range(1, 6):
        book.step(np.zeros(book.shape))
        assert book.depth[0, 0, 0] == pytest.approx(full[0, 0, 0] * (1 - 0.75 ** (k + 1)))
        np.testing.assert_array_equal(book.depth[1], full[1])


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("market", [MarketBatch, CrossingMarket])
def test_refill_remains_local_in_time_and_balances_settle(market, shared):
    tape = synthetic_tape(38, 20, 3, 3, "shock")
    cfg = replace(STANDARD, shared=shared, depth=0.08)
    book = market(tape, 7, cfg, refill=0.25)
    rng = np.random.default_rng(13)
    for _ in range(tape.steps):
        mid, wealth, previous = book.mid.copy(), book.wealth.copy(), book.available.copy()
        obs, _, _, info = book.step(rng.uniform(-1, 1, size=book.shape))
        np.testing.assert_allclose(book.cash + (book.units * mid).sum(-1), wealth - info["cost"])
        assert np.all(book.cash >= 0) and np.all(book.units >= 0)
        outside = info["notional"] - info["crossed"]
        buys, sells = np.maximum(outside, 0), np.maximum(-outside, 0)
        if shared:
            buys = buys.sum(axis=1, keepdims=True)
            sells = sells.sum(axis=1, keepdims=True)
        volume = np.maximum(buys, sells)
        full = cfg.depth * cfg.initial_wealth * tape.depth[book.t - 1, :, None]
        np.testing.assert_allclose(book.available, 0.25 + 0.75 * (previous - volume / full))
        assert np.isfinite(obs).all()


@pytest.mark.parametrize("refill", [0, -1, 1.01, np.inf, np.nan])
def test_invalid_refill(refill):
    with pytest.raises(ValueError, match="refill"):
        Match(flat_tape(), refill=refill)


@pytest.mark.parametrize("delay", [0, 1])
def test_cumulative_signal_matches_explicit_state_tree(delay):
    filt = RegimeFilter(1, 2)
    filt.probabilities[:] = [0.63, 0.23, 0.14]
    filt.last[:] = [-1.7, 0.2]
    # Integrate paths of the latent Markov chain, independently of the recursion.
    for remaining in range(1, 7):
        total = 0
        for k in range(delay + 1, min(delay + 4, remaining) + 1):
            for states in itertools.product(range(3), repeat=k):
                mass = filt.probabilities[0, states[0]]
                for i, j in itertools.pairwise(states):
                    mass *= filt.transition[i, j]
                total += mass * np.prod(filt.phi[list(states)])
        np.testing.assert_allclose(
            filt.cumulative_forecast(delay, 4, remaining), total * filt.last, atol=1e-12
        )


def test_forecast_stops_when_delayed_orders_expire():
    run = Challenger(configuration("horizon", 7))
    tape = synthetic_tape(7, 5, 2, 3)
    market = Match(tape, horizon=4, delay=1, refill=0.25)
    for _ in range(4):
        market.advance(run.reference.agents, np.full((2, 3), 0.8))
    assert np.any(market.filter.last != 0)
    np.testing.assert_array_equal(market.inputs()[..., -1], 0)
    with pytest.raises(ValueError, match="signal"):
        Match(tape, signal="blind", horizon=4)


def test_factorial_design_holds_initialization_tape_and_delay_fixed(tmp_path):
    runs = {
        key: Challenger(replace(configuration(key, 7), steps=8, markets=4)) for key in ("regime", *CONDITIONS)
    }
    baseline = runs["regime"]
    for run in runs.values():
        for a, b in zip(run.agent.model.parameters(), baseline.agent.model.parameters(), strict=True):
            assert torch.equal(a, b)
    for _ in range(3):
        books = {k: r.training_match() for k, r in runs.items()}
        assert len(set(b.delay for b in books.values())) == 1
        assert books["regime"].book.refill == books["forecast_only"].book.refill == 1
        assert books["refill_only"].book.refill == books["horizon"].book.refill
        for m in books.values():
            assert m.book.config == books["regime"].book.config
            np.testing.assert_array_equal(m.book.tape.prices, books["regime"].book.tape.prices)
            np.testing.assert_array_equal(m.book.tape.depth, books["regime"].book.tape.depth)
        for r in runs.values():
            r.train_step()
    trial = tmp_path / "fit.pt"
    runs["horizon"].save(trial)
    resumed = Challenger.load(trial)
    assert resumed.config == runs["horizon"].config
    assert resumed.train_step() == runs["horizon"].train_step()


def test_paired_bootstrap_and_score_match_seed_averages():
    sample = np.zeros((2, 4, len(ARMS), len(METRICS)))
    sample[0, :, 0, 0] = 0.12
    sample[1, :, 0, 0] = -0.08
    sample[:, :, 0, 1] = 0.05
    table = summarize([estimate(sample, np.array([[0, 0, 1, 2], [3, 3, 3, 0]]))])
    np.testing.assert_allclose(table["regime"]["gap_ci"], [0.02, 0.02])
    np.testing.assert_allclose(table["regime"]["score_gap_ci"], [0.01, 0.01])
    np.testing.assert_allclose(table["regime"]["seed_gaps"], [0.12, -0.08])


def test_small_study_pools_the_correct_axes():
    agents = {key: Challenger(replace(configuration(key, 7), steps=8)) for key in ("regime", *CONDITIONS)}
    saved = {}
    report = evaluate([agents], 3, 10, 1, 0.25, saved, log=lambda _: None)
    json.dumps(report, allow_nan=False)
    assert list(saved) == list(SCENARIOS)
    assert all(a.shape == (1, 3, len(ARMS), len(METRICS)) for a in saved.values())
    for i, name in enumerate(ARMS):
        actual = report["overall"][name]
        for j, metric in enumerate(METRICS):
            assert actual[metric] == pytest.approx(np.mean([a[:, :, i, j].mean() for a in saved.values()]))
    assert report["overall"]["hold"]["cost"] == 0
