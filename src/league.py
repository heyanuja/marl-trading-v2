"""Train a seventh trader against the frozen v2 population."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .agents.models import ActorCritic, peer_features
from .agents.ppo_agent import PPOAgent, PPOConfig
from .agents.regime import RegimeFilter, order_filter
from .environment.crossing import CrossingMarket
from .environment.market import synthetic_tape
from .environment.trading_env import STANDARD, Feature, MarketBatch
from .experiment import SEATS, Experiment, decide

PLAYERS = (*SEATS, "Regime PPO")
REGIME = len(PLAYERS) - 1
SIGNALS = ("regime", "blind", "rolling")
REFERENCE = Path(__file__).resolve().parents[1] / "examples" / "study"


@dataclass(frozen=True)
class LeagueConfig:
    seed: int
    markets: int = 32
    steps: int = 96
    assets: int = 3
    lag_probability: float = 0.5
    risk: float = 0.18
    credit: float = 0.9
    ppo: PPOConfig = PPOConfig(prior_scale=6.0, entropy=0.002)
    signal: str = "regime"
    horizon: int = 1
    mixed_refill: bool = False

    def __post_init__(self):
        if self.horizon not in (1, 4) or (self.horizon != 1 and self.signal != "regime"):
            raise ValueError("The four-move forecast requires the regime signal")
        if self.signal not in SIGNALS:
            raise ValueError("Unknown signal")
        if min(self.markets, self.steps, self.assets) < 1 or self.seed < 0:
            raise ValueError("Invalid training dimensions or seed")
        if not 0 <= self.lag_probability <= 1 or not 0 <= self.risk < np.inf or not 0 <= self.credit <= 1:
            raise ValueError("Invalid latency probability, downside or baseline weight")


def rolling_forecast(local, delay):
    """Apply the adaptive rule's public AR coefficient a second time under latency."""
    forecast = local[..., Feature.FORECAST]
    if delay:
        move = local[..., Feature.RETURN]
        coef = np.divide(forecast, move, out=np.zeros_like(move), where=move != 0)
        forecast = np.clip(coef, -1, 1) * forecast
    return forecast


class Match:
    """All seats face the same book, latency and price path."""

    def __init__(
        self,
        tape,
        config=STANDARD,
        *,
        delay=0,
        crossing=True,
        guest=False,
        warmup=None,
        signal="regime",
        refill=1.0,
        horizon=1,
    ):
        if signal not in SIGNALS:
            raise ValueError("Unknown signal")
        if horizon not in (1, 4) or (horizon != 1 and signal != "regime"):
            raise ValueError("The four-move forecast requires the regime signal")
        self.horizon = horizon
        self.signal = signal
        if delay not in (0, 1):
            raise ValueError("Only immediate and one-step settlement are supported")
        book = CrossingMarket if crossing else MarketBatch
        self.guest = guest
        self.book = book(tape, len(PLAYERS) + int(guest), config, refill=refill)
        self.delay = delay
        self.pending = np.zeros(self.book.shape)
        self.filter = RegimeFilter(self.book.markets, self.book.assets)
        if warmup is not None:
            # Public prices immediately preceding the first quote, with no prior trading.
            quotes = np.concatenate((warmup, tape.prices[:1]), axis=0)
            if not np.isfinite(quotes).all() or (quotes <= 0).any():
                raise ValueError("Warm-up prices must be positive and finite")
            for move in 100 * np.log(quotes[1:] / quotes[:-1]):
                self.book.observe_move(move[:, None, :])
                self.filter.update(move)
        self.obs = self.book.observe()

    def inputs(self):
        local, pending = self.obs[:, REGIME], self.pending[:, REGIME]
        if self.signal == "blind":
            return self.filter.features(local, np.zeros_like(pending), 0)
        fields = self.filter.features(
            local, pending, self.delay, horizon=self.horizon, remaining=self.book.tape.steps - self.book.t
        )
        if self.signal == "rolling":
            fields[..., -6:-3] = (0.25, 0.5, 0.25)
            fields[..., -1] = rolling_forecast(local, self.delay)
        return fields

    def advance(self, opponents, command, guest_order=None):
        cfg = self.book.config
        weak = 0.5 if self.signal == "rolling" else self.filter.probabilities[:, [1]]
        filtered = order_filter(command, weak, cfg.fee_bps + cfg.half_spread_bps)
        return self.submit(opponents, filtered, guest_order)

    def submit(self, opponents, eligible, guest_order=None):
        """Pass policy orders, including any policy-specific gate, to the common market."""
        submitted = np.empty_like(self.pending)
        if self.guest != (guest_order is not None):
            raise ValueError("Submit a guest order exactly when a guest seat is open")
        if self.guest:
            order = np.asarray(guest_order)
            if (
                order.shape != submitted[:, -1].shape
                or not np.isfinite(order).all()
                or (np.abs(order) > 1).any()
            ):
                raise ValueError("Invalid guest order")
            submitted[:, -1] = order
        submitted[:, :REGIME] = decide(opponents, self.obs[:, :REGIME])
        submitted[:, REGIME] = eligible
        executed = self.pending if self.delay else submitted
        self.obs, reward, _, info = self.book.step(executed)
        if self.delay:
            self.pending = submitted
        self.filter.update(self.book.last_move[:, 0])
        return reward, info


def inventory_baseline(observations, prices, decay=0.65):
    """Approximate the price move on each pre-order portfolio for policy credit.

    Training only. The tape is exogenous and current weights were fixed before
    drawing this command. Their product is conditionally independent of that
    draw. The critic still targets the realized, risk-adjusted return.
    """
    moves = 100 * np.log(prices[1:] / prices[:-1])
    for t in reversed(range(len(moves) - 1)):
        moves[t] += decay * moves[t + 1]
    weights = observations[..., Feature.WEIGHT]
    return (weights * torch.as_tensor(moves, dtype=weights.dtype)).sum(dim=-1)


class Challenger:
    """A residual continuous policy with a causal filter and a cost-dependent gate."""

    def __init__(self, config, reference=None):
        self.config = config
        self.reference = reference or Experiment.load(REFERENCE / f"seed-{config.seed}.pt")
        if self.reference.config.seed != config.seed:
            raise ValueError("Opponent and challenger seeds must match")
        torch.manual_seed(config.seed)
        model = ActorCritic(prior_scale=config.ppo.prior_scale, inputs=len(Feature) + 6, prior_index=-1)
        self.agent = PPOAgent(config.ppo, model=model)
        self.history = []
        self.rng = torch.get_rng_state()

    def training_match(self):
        cfg = self.config
        seed = [10, cfg.seed, len(self.history)]
        rng = np.random.default_rng([11, *seed])
        scenario = "train" if rng.random() < 0.85 else "noise"
        tape = synthetic_tape(seed, cfg.steps, cfg.markets, cfg.assets, scenario)
        # Mirror some episodes in log price so that a large jump can go either way.
        mirror = rng.random(cfg.markets) < 0.5
        tape.prices[:, mirror] = 100**2 / tape.prices[:, mirror]
        book = replace(STANDARD, depth=rng.uniform(0.12, 0.5), fee_bps=rng.uniform(0, 6))
        delay = int(rng.random() < cfg.lag_probability)
        # Draw last so all four conditions share the original tape and lag schedule.
        refill = 0.25 if cfg.mixed_refill and rng.random() < 0.5 else 1.0
        return Match(tape, book, delay=delay, signal=cfg.signal, refill=refill, horizon=cfg.horizon)

    def train_step(self):
        torch.set_rng_state(self.rng)
        match = self.training_match()
        records = []
        for _ in range(self.config.steps):
            local = torch.from_numpy(match.inputs())
            peers = peer_features(torch.from_numpy(match.obs), REGIME)
            latent, logp = self.agent.sample(local)
            reward, _ = match.advance(self.reference.agents, latent.tanh().numpy())
            utility = reward[:, REGIME] - self.config.risk * np.minimum(0, reward[:, REGIME]) ** 2
            records.append((local, peers, latent, logp, torch.tensor(utility, dtype=torch.float32)))
        data = [torch.stack(fields) for fields in zip(*records, strict=True)]
        baseline = None
        if self.config.credit:
            baseline = self.config.credit * inventory_baseline(data[0], match.book.tape.prices)
        diagnostics = self.agent.update(*data, baseline=baseline)
        self.rng = torch.get_rng_state()
        row = {
            "update": len(self.history) + 1,
            "delay": match.delay,
            "returns": (match.book.wealth.mean(axis=0) / match.book.config.initial_wealth - 1).tolist(),
            "diagnostics": diagnostics,
        }
        self.history.append(row)
        return row

    def save(self, path):
        torch.save(
            {
                "version": 1,
                "config": asdict(self.config),
                "model": self.agent.model.state_dict(),
                "optimizer": self.agent.optimizer.state_dict(),
                "history": self.history,
                "rng": self.rng,
            },
            path,
        )

    @classmethod
    def load(cls, path, reference=None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError("Unknown challenger checkpoint format")
        cfg = state["config"]
        cfg["ppo"] = PPOConfig(**cfg["ppo"])
        cfg.setdefault("credit", 0.0)
        run = cls(LeagueConfig(**cfg), reference)
        run.agent.model.load_state_dict(state["model"])
        run.agent.optimizer.load_state_dict(state["optimizer"])
        run.history, run.rng = state["history"], state["rng"]
        return run
