"""A simultaneous market with finite liquidity and long-only cash accounts."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from gymnasium import spaces

from .market import Tape, synthetic_tape

BPS = 10_000


@dataclass(frozen=True)
class MarketConfig:
    initial_wealth: float = 10_000.0
    max_order: float = 0.15  # maximum fraction of NAV per asset and step
    depth: float = 0.30  # each side, in multiples of initial account value
    fee_bps: float = 2.0
    half_spread_bps: float = 2.0
    impact_bps: float = 12.0  # average additional cost when the entire side fills
    shared: bool = True

    def __post_init__(self):
        if not 0 < self.max_order <= 1 or not 0 < self.initial_wealth < np.inf or not 0 < self.depth < np.inf:
            raise ValueError("Invalid order limit, starting wealth or depth")
        costs = self.fee_bps, self.half_spread_bps, self.impact_bps
        if not all(x >= 0 for x in costs) or not sum(costs) < BPS:
            raise ValueError("Trading costs must be nonnegative and sum to less than 10,000 bp")


STANDARD = MarketConfig()


class Feature(IntEnum):
    WEIGHT = 0
    CASH = 1
    RETURN = 2
    FAST = 3
    SLOW = 4
    VOLATILITY = 5
    AUTOCOV = 6
    DEPTH = 7
    BUY_USAGE = 8
    SELL_USAGE = 9
    LAST_FILL = 10
    FIXED_COST = 11
    IMPACT = 12
    TIME_LEFT = 13
    FORECAST = 14


def _fraction_available(available, requested):
    """Scale only over-subscribed orders, including when available is zero."""
    return np.divide(available, requested, out=np.ones_like(requested), where=requested > available)


class MarketBatch:
    """Vectorized market. Shapes are [market, agent, asset, (feature)].

    Buyers share an ask ladder and sellers share a bid ladder. A competitive
    outside market maker takes residual inventory. The price impact is temporary
    and paid on execution, so an agent cannot mark up its own unsold inventory.
    """

    def __init__(self, tape: Tape, agents: int, config=STANDARD, *, refill=1.0):
        if agents < 1:
            raise ValueError("At least one agent is required")
        if not 0 < refill <= 1:
            raise ValueError("The refill fraction must be in (0, 1]")
        self.refill = refill
        self.tape, self.config = tape, config
        self.t = 0
        self.markets, self.assets = tape.prices.shape[1:]
        self.agents = agents
        self.shape = (self.markets, agents, self.assets)
        # Every seat inherits the same portfolio, including a cash sleeve.
        sleeve = config.initial_wealth / (self.assets + 1)
        self.cash = np.full(self.shape[:2], sleeve, dtype=np.float64)
        self.units = np.broadcast_to(sleeve / self.mid, self.shape).copy()
        self.wealth = np.full_like(self.cash, config.initial_wealth)
        self.last_fill = np.zeros(self.shape)
        self.buy_usage = self.sell_usage = np.zeros(self.shape)
        zero = np.zeros_like(self.mid)
        self.last_move = self.fast = self.slow = self.covariance = zero
        self.available = np.ones_like(zero)
        self.variance = np.ones_like(zero)
        self.lag_energy = np.ones_like(zero)

    @property
    def mid(self):
        return self.tape.prices[self.t, :, None, :]

    @property
    def depth(self):
        # Terminal observations have no next quote.
        full = self.tape.depth[min(self.t, self.tape.steps - 1), :, None] * (
            self.config.initial_wealth * self.config.depth
        )
        return full if self.refill == 1 else full * self.available

    def observe(self):
        cfg = self.config
        obs = np.empty((*self.shape, len(Feature)), dtype=np.float32)
        # A pooled, exponentially weighted AR(1) estimate, using only past moves.
        beta = self.covariance.mean(-1, keepdims=True) / (self.lag_energy.mean(-1, keepdims=True) + 0.10)
        fields = (
            self.units * self.mid / self.wealth[..., None],
            (self.cash / self.wealth)[..., None],
            self.last_move,
            self.fast,
            self.slow,
            np.sqrt(self.variance),
            self.covariance / (self.variance + 0.2),
            self.depth / cfg.initial_wealth,
            self.buy_usage,
            self.sell_usage,
            self.last_fill,
            (cfg.fee_bps + cfg.half_spread_bps) / 10,
            cfg.impact_bps / 20,
            1 - self.t / self.tape.steps,
            np.clip(beta, -1, 1) * self.last_move,
        )
        for i, x in enumerate(fields):
            obs[..., i] = x
        return obs

    def _fill_side(self, requests, depth):
        total = requests.sum(axis=1, keepdims=True) if self.config.shared else requests
        fills = requests * _fraction_available(depth, total)
        usage = np.minimum(total / depth, 1)
        cfg = self.config
        rate = (cfg.fee_bps + cfg.half_spread_bps + cfg.impact_bps * usage) / BPS
        return fills, usage, fills * rate

    def _clear(self, orders, offers, depth):
        cfg = self.config
        sold, self.sell_usage, sell_cost = self._fill_side(offers, depth)
        cash = self.cash + (sold - sell_cost).sum(axis=-1)

        # Reserve the worst possible ask cost before the simultaneous auction.
        # Unused reserves stay in cash. No order can spend another seat's cash.
        bids = np.maximum(orders, 0)
        reserve = 1 + (cfg.fee_bps + cfg.half_spread_bps + cfg.impact_bps) / BPS
        bids *= _fraction_available(cash, bids.sum(axis=-1) * reserve)[..., None]
        bought, self.buy_usage, buy_cost = self._fill_side(bids, depth)
        self.cash = np.maximum(cash - (bought + buy_cost).sum(axis=-1), 0)
        return bids, bought, sold, buy_cost + sell_cost, np.zeros_like(bids)

    def observe_move(self, move):
        """Update public statistics from one completed log move in percentage points."""
        self.lag_energy = 0.90 * self.lag_energy + 0.10 * self.last_move**2
        self.covariance = 0.90 * self.covariance + 0.10 * move * self.last_move
        self.variance = 0.90 * self.variance + 0.10 * move**2
        self.fast = 0.55 * self.fast + 0.45 * move
        self.slow = 0.90 * self.slow + 0.10 * move
        self.last_move = move

    def step(self, actions):
        """Settle every seat at once, then mark at the next exogenous mid."""
        if self.t >= self.tape.steps:
            raise RuntimeError("Episode ended. Start a fresh market.")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != self.shape or not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
            raise ValueError(f"Expected finite actions in [-1, 1] of shape {self.shape}")

        cfg, old_mid, depth = self.config, self.mid, self.depth
        old_nav = self.wealth
        budget = cfg.max_order * old_nav[..., None]
        orders = actions * budget
        holdings = self.units * old_mid
        offers = np.minimum(np.maximum(-orders, 0), holdings)
        bids, bought, sold, costs, crossed = self._clear(orders, offers, depth)
        if self.refill < 1:
            # Both sides share an asset's outside liquidity. Internal matches
            # use none. Subtract actual outside usage before replenishing.
            used = np.maximum(self.buy_usage, self.sell_usage)
            self.available = self.refill + (1 - self.refill) * self.available * (1 - used)
        self.units = np.maximum(holdings - sold + bought, 0) / old_mid
        self.last_fill = (bought - sold) / budget

        self.t += 1
        move = 100 * np.log(self.mid / old_mid)
        self.observe_move(move)
        self.wealth = self.cash + (self.units * self.mid).sum(axis=-1)

        reward = 100 * np.log(self.wealth / old_nav)
        cost = costs.sum(axis=-1)
        traded = (bought + sold).sum(axis=-1)
        info = {
            "wealth": self.wealth,
            "cash": self.cash,
            "notional": bought - sold,
            "requested": bids - offers,
            "cost": cost,
            "fees": traded * (cfg.fee_bps / BPS),
            "crossed": crossed,
            "spread": (traded - np.abs(crossed).sum(axis=-1)) * (cfg.half_spread_bps / BPS),
            "turnover": traded / old_nav,
        }
        return self.observe(), reward, self.t == self.tape.steps, info


class TradingEnv:
    """Single-market facade with joint Gymnasium spaces and per-agent rewards."""

    def __init__(self, num_agents=2, num_resources=3, max_steps=96, *, config=STANDARD, scenario="rotation"):
        if min(num_agents, num_resources, max_steps) < 1:
            raise ValueError("Agent count, resource count and episode length must be positive")
        self.num_agents, self.num_resources, self.max_steps = num_agents, num_resources, max_steps
        self.config, self.scenario = config, scenario
        shape = (num_agents, num_resources)
        self.action_space = spaces.Box(-1, 1, shape=shape, dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(*shape, len(Feature)), dtype=np.float32)
        self.market = None

    def reset(self, *, seed=None, options=None):
        tape = synthetic_tape(seed, self.max_steps, 1, self.num_resources, self.scenario)
        self.market = MarketBatch(tape, self.num_agents, self.config)
        if seed is not None:
            self.action_space.seed(seed)
        return self.market.observe()[0], {"prices": self.prices.copy()}

    @property
    def prices(self):
        return self.market.mid[0, 0]

    def step(self, actions):
        if self.market is None:
            raise RuntimeError("Call reset() before step()")
        obs, rewards, done, info = self.market.step(np.asarray(actions)[None])
        return (
            obs[0],
            rewards[0],
            done,
            False,
            {"prices": self.prices.copy(), **{k: v[0] for k, v in info.items()}},
        )
