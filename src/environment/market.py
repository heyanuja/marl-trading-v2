"""Reproducible price and quoted-depth paths, independent of the order book."""

from dataclasses import dataclass

import numpy as np

SCENARIOS = ("rotation", "trend", "reversal", "shock", "noise")
EVENTS = ("crash", "neutral", "rally")


@dataclass(frozen=True)
class Tape:
    """Time × markets × assets. Quotes at t are visible before trading at t."""

    prices: np.ndarray
    depth: np.ndarray
    event_steps: np.ndarray | None = None  # one-indexed closing marks, evaluation only

    def __post_init__(self):
        if self.prices.ndim != 3 or min(self.prices.shape) < 1 or len(self.prices) < 2:
            raise ValueError("Expected at least two price rows, one market and one asset")
        if self.depth.shape != self.prices[:-1].shape:
            raise ValueError("Supply a depth multiplier for every trading interval")
        for field in (self.prices, self.depth):
            if not np.isfinite(field).all() or (field <= 0).any():
                raise ValueError("Prices and depth must be finite and positive")

    @property
    def steps(self):
        return len(self.prices) - 1


def synthetic_tape(seed, steps=96, markets=1, assets=3, scenario="rotation", *, event="crash"):
    """Simulate correlated, heteroskedastic log returns in parallel.

    Each market has its own random stream. Increasing the batch size preserves
    the original paths. 'train' samples a mixture, without exposing the label.
    """
    if event not in EVENTS or (event != "crash" and scenario != "shock"):
        raise ValueError("Alternative jumps require the shock scenario")
    if scenario not in (*SCENARIOS, "train"):
        raise ValueError(f"Unknown scenario: {scenario}")
    if min(steps, markets, assets) < 1:
        raise ValueError("steps, markets and assets must be positive")

    innovations = np.empty((steps, markets, assets))
    liquidity = np.empty_like(innovations)
    persistence = np.zeros((steps, markets, 1))
    jumps = np.zeros_like(persistence)
    noise = np.zeros((markets, 1), dtype=bool)
    time = np.arange(steps)
    event_steps = np.zeros(markets, dtype=int)
    for i, stream in enumerate(np.random.SeedSequence(seed).spawn(markets)):
        rng = np.random.default_rng(stream)
        mode = rng.choice(SCENARIOS, p=[0.45, 0.2, 0.15, 0.15, 0.05]) if scenario == "train" else scenario
        common = rng.standard_normal((steps, 1))
        individual = rng.standard_normal((steps, assets))
        innovations[:, i] = 0.5 * common + np.sqrt(0.75) * individual
        liquidity[:, i] = rng.uniform(0.65, 1.35, (steps, assets))
        positive = rng.uniform(0.32, 0.58)
        negative = -rng.uniform(0.32, 0.58)
        if mode == "rotation":
            # A random number of persistent and mean-reverting stretches.
            switch = np.cumsum(rng.random(steps) < 0.045) + rng.integers(2)
            persistence[:, i, 0] = np.where(switch % 2, positive, negative)
        elif mode == "trend":
            persistence[:, i, 0] = positive
        elif mode == "reversal":
            persistence[:, i, 0] = negative
        elif mode == "shock":
            persistence[:, i, 0] = positive * 0.6
            onset = int(rng.uniform(0.3, 0.7) * steps)
            age = time - onset
            event_steps[i] = onset + 1
            # Draw the jump in every arm to keep all other innovations paired.
            magnitude = rng.uniform(0.055, 0.105)
            jumps[onset, i, 0] = {"crash": -magnitude, "neutral": 0, "rally": magnitude}[event]
            # The liquidity drought follows the surprise, never precedes it.
            liquidity[(age > 0) & (age <= 12), i] *= 0.22
            innovations[(age > 0) & (age <= 12), i] *= 1.8
        else:
            noise[i] = True

    previous = np.zeros((markets, assets))
    variance = np.full_like(previous, 0.01**2)
    prices = np.empty((steps + 1, markets, assets))
    prices[0] = 100.0
    for t, phi in enumerate(persistence):
        shock = np.sqrt(variance) * innovations[t]
        # The noise control has zero conditional expected simple return.
        move = phi * previous + shock + jumps[t] - 0.5 * variance
        prices[t + 1] = prices[t] * np.exp(move)
        previous = move
        variance = np.where(
            noise, 0.01**2, np.clip(0.08 * 0.01**2 + 0.82 * variance + 0.1 * shock**2, 0.005**2, 0.03**2)
        )
    return Tape(prices, liquidity, event_steps if scenario == "shock" else None)
