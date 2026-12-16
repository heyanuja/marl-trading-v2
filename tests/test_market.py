import numpy as np
import pytest

from src.environment.market import SCENARIOS, Tape, synthetic_tape
from src.environment.trading_env import Feature, MarketBatch, MarketConfig, TradingEnv


def flat(steps=2, assets=1):
    prices = np.full((steps + 1, 1, assets), 100.0)
    return Tape(prices, np.ones_like(prices[:-1]))


@pytest.mark.parametrize("scenario", (*SCENARIOS, "train"))
def test_reproducible_paths_across_batch_sizes(scenario):
    one = synthetic_tape(23, scenario=scenario)
    batch = synthetic_tape(23, markets=4, scenario=scenario)
    np.testing.assert_array_equal(one.prices[:, 0], batch.prices[:, 0])
    np.testing.assert_array_equal(one.depth[:, 0], batch.depth[:, 0])
    assert not np.array_equal(batch.prices[:, 0], batch.prices[:, 1])


def test_joint_spaces_and_seeding():
    env = TradingEnv(4, 2, 3)
    results = []
    for _ in range(2):
        obs, _ = env.reset(seed=123)
        assert env.observation_space.contains(obs)
        for t in range(3):
            obs, reward, done, truncated, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            assert reward.shape == (4,) and done == (t == 2) and not truncated
            results.append(info["wealth"])
        with pytest.raises(RuntimeError):
            env.step(env.action_space.sample())
    np.testing.assert_array_equal(results[:3], results[3:])


def test_flat_markets_cannot_manufacture_returns():
    market = MarketBatch(flat(), 2)
    _, rewards, _, info = market.step([[[1], [0]]])
    assert rewards[0, 0] < 0 and rewards[0, 1] == 0
    assert info["wealth"][0, 0] == pytest.approx(10_000 - info["cost"][0, 0])
    market.step([[[-1], [0]]])
    assert market.wealth[0, 0] < 10_000 and market.wealth[0, 1] == 10_000


def test_depth_is_shared_pro_rata_and_order_independent():
    actions = np.array([[[1.0], [0.5], [-0.6]]])
    config = MarketConfig(depth=0.09)
    for permutation in ([0, 1, 2], [2, 1, 0], [1, 0, 2]):
        market = MarketBatch(flat(), 3, config)
        _, _, _, info = market.step(actions[:, permutation])
        expected = np.array([600, 300, -900])[permutation]
        np.testing.assert_allclose(info["notional"][0, :, 0], expected)
        np.testing.assert_allclose(info["cost"][0], abs(expected) * 16 / 10_000)


@pytest.mark.parametrize("shared", [True, False])
def test_budget_conservation_and_log_returns(shared):
    rng = np.random.default_rng(42)
    tape = synthetic_tape(83, 60, 12, 4, "train")
    market = MarketBatch(tape, 6, MarketConfig(shared=shared, max_order=0.95))
    cumulative = 0
    for _ in range(tape.steps):
        nav, mid, depth = market.wealth, market.mid, market.depth
        actions = rng.choice([-1, 0, 1], size=market.shape)
        obs, rewards, _, info = market.step(actions)
        cumulative = cumulative + rewards
        assert (market.cash >= 0).all() and (market.units >= 0).all()
        pnl = (market.units * (market.mid - mid)).sum(axis=-1)
        np.testing.assert_allclose(market.wealth - nav, pnl - info["cost"], atol=1e-9)
        np.testing.assert_allclose(obs[..., 0, Feature.CASH] + obs[..., Feature.WEIGHT].sum(-1), 1, atol=1e-6)
        for direction in (1, -1):
            filled = np.maximum(direction * info["notional"], 0)
            if shared:
                filled = filled.sum(axis=1, keepdims=True)
            assert (filled <= depth + 1e-8).all()
    np.testing.assert_allclose(cumulative, 100 * np.log(market.wealth / 10_000), atol=1e-10)


def test_empty_inventory_can_reenter():
    market = MarketBatch(flat(), 1, MarketConfig(max_order=1, depth=1))
    market.step([[[-1]]])
    assert market.units.item() == 0
    market.step([[[1]]])
    assert market.units.item() > 0


def test_quoting_does_not_see_future_prices_or_depth():
    tape = flat(4)
    other = flat(4)
    other.prices[3:] = 200
    other.depth[3:] = 0.02
    a, b = MarketBatch(tape, 2), MarketBatch(other, 2)
    for _ in range(3):
        np.testing.assert_array_equal(a.observe(), b.observe())
        x, y = (m.step(np.ones(m.shape))[3] for m in (a, b))
        np.testing.assert_array_equal(x["notional"], y["notional"])
    assert not np.array_equal(a.observe(), b.observe())


@pytest.mark.parametrize("actions", [[1], [[[1.1]]], [[[np.nan]]], [[[np.inf]]]])
def test_bad_orders_are_rejected_before_mutation(actions):
    market = MarketBatch(flat(), 1)
    with pytest.raises(ValueError):
        market.step(actions)
    assert market.t == 0 and market.wealth.item() == 10_000


def test_matched_events_only_diverge_after_same_orders():
    variants = [synthetic_tape(38, 48, 3, 3, "shock", event=mode) for mode in ("crash", "neutral", "rally")]
    crash, neutral, rally = variants
    for alternative in variants[1:]:
        np.testing.assert_array_equal(alternative.depth, crash.depth)
        np.testing.assert_array_equal(alternative.event_steps, crash.event_steps)
    for path, step in enumerate(crash.event_steps):
        np.testing.assert_array_equal(crash.prices[:step, path], rally.prices[:step, path])
        assert np.all(crash.prices[step, path] < neutral.prices[step, path])
        assert np.all(rally.prices[step, path] > neutral.prices[step, path])
    np.testing.assert_allclose(np.sqrt(crash.prices * rally.prices), neutral.prices, atol=1e-11)
    with pytest.raises(ValueError):
        synthetic_tape(3, scenario="trend", event="rally")
