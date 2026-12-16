"""Cash, inventory and allocation invariants of the shared auction."""

from dataclasses import replace

import numpy as np
import pytest

from src.environment.crossing import CrossingMarket
from src.environment.market import Tape, synthetic_tape
from src.environment.trading_env import STANDARD, MarketBatch


def flat(agents, **config):
    tape = Tape(np.full((2, 1, 1), 100.0), np.ones((1, 1, 1)))
    return CrossingMarket(tape, agents, replace(STANDARD, **config))


def test_crossing_at_midpoint_uses_no_outside_depth():
    market = flat(3, depth=0.00001)
    _, _, _, info = market.step([[[1], [-0.2], [-0.8]]])
    np.testing.assert_allclose(info["crossed"], info["notional"])
    np.testing.assert_allclose(info["notional"].ravel(), [1500, -300, -1200])
    np.testing.assert_allclose(info["cost"].ravel(), [0.3, 0.06, 0.24])
    np.testing.assert_allclose(info["spread"], 0)
    np.testing.assert_allclose(market.buy_usage + market.sell_usage, 0)
    assert market.wealth.sum() == pytest.approx(30_000 - 0.6)
    assert market.units.sum() == pytest.approx(150)


def test_pro_rata_distribution_and_outside_cost_on_imbalance():
    book = flat(3, depth=0.03)
    _, _, _, info = book.step([[[1], [0.5], [-0.5]]])
    # $750 is crossed and the $300 outside ask is shared 2:1.
    np.testing.assert_allclose(info["crossed"].ravel(), [500, 250, -750])
    np.testing.assert_allclose(info["notional"].ravel(), [700, 350, -750])
    np.testing.assert_allclose(info["spread"].ravel(), [0.04, 0.02, 0])
    np.testing.assert_allclose(info["cost"].ravel(), [0.42, 0.21, 0.15])
    np.testing.assert_allclose(book.buy_usage, 1)
    np.testing.assert_allclose(book.sell_usage, 0)


@pytest.mark.parametrize("depth", [0.001, 0.1, 1.2])
def test_auction_is_solvent_symmetric_and_conserves_value(depth):
    tape = synthetic_tape(103, 48, 8, 5, "shock")
    cfg = replace(STANDARD, depth=depth, max_order=1, impact_bps=1_200)
    book, shuffled = (CrossingMarket(tape, 8, cfg) for _ in range(2))
    rng = np.random.default_rng(12)
    perm = rng.permutation(8)
    for _ in range(tape.steps):
        orders = rng.uniform(-1, 1, book.shape)
        old_mid, nav = book.mid, book.wealth
        _, _, _, info = book.step(orders)
        shuffled.step(orders[:, perm])
        crossed, volume = info["crossed"], info["notional"]
        assert (book.units >= 0).all() and (book.cash >= 0).all()
        assert np.all(np.abs(crossed) <= np.abs(volume) + 1e-9)
        assert np.all(np.abs(volume) <= np.abs(info["requested"]) + 1e-9)
        np.testing.assert_allclose(crossed.sum(axis=1), 0, atol=1e-9)
        np.testing.assert_allclose(book.cash + (book.units * old_mid).sum(axis=-1), nav - info["cost"])
        np.testing.assert_allclose(book.wealth[:, perm], shuffled.wealth, atol=1e-8)
        np.testing.assert_allclose(book.cash[:, perm], shuffled.cash, atol=1e-8)


def test_independent_books_have_no_crosses():
    tape = synthetic_tape(112, 12, 2, 3)
    config = replace(STANDARD, shared=False)
    book, external = (kind(tape, 4, config) for kind in (CrossingMarket, MarketBatch))
    rng = np.random.default_rng(900)
    for _ in range(tape.steps):
        orders = rng.uniform(-1, 1, book.shape)
        _, _, _, info = book.step(orders)
        external.step(orders)
        np.testing.assert_array_equal(book.wealth, external.wealth)
        assert not info["crossed"].any()
