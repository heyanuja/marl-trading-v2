"""An online filter for the public price history. No privileged regime inputs."""

import numpy as np


class RegimeFilter:
    """Three-state Markov filter with robust, volatility-scaled likelihoods.

    Columns are reversal, weak signal, and trend. Approximate each state by
    a common AR(1) coefficient. Correlated assets count as partial evidence.
    """

    phi = np.array([-0.45, 0.0, 0.45])
    transition = np.array([[0.955, 0.020, 0.025], [0.008, 0.984, 0.008], [0.025, 0.020, 0.955]])

    def __init__(self, markets, assets):
        self.probabilities = np.tile([0.25, 0.5, 0.25], (markets, 1))
        self.last = np.zeros((markets, assets))
        self.variance = np.ones_like(self.last)

    @property
    def forecast(self):
        return (self.probabilities @ self.phi)[:, None] * self.last

    def update(self, move):
        """Assimilate one completed move, in log percentage points."""
        scale = np.sqrt(self.variance)
        lag = np.clip(self.last / scale, -3, 3)
        observation = np.clip(move / scale, -3, 3)
        # Multiply by the inverse equicorrelation matrix (rho = 1/4).
        precision_lag = (lag - lag.sum(axis=1, keepdims=True) / (3 + lag.shape[1])) / 0.75
        cross = np.sum(precision_lag * observation, axis=1, keepdims=True)
        energy = np.sum(precision_lag * lag, axis=1, keepdims=True)
        log_likelihood = self.phi * cross - 0.5 * self.phi**2 * energy
        logits = np.log(self.probabilities) + log_likelihood
        mass = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.probabilities = (mass / mass.sum(axis=1, keepdims=True)) @ self.transition
        self.variance = 0.94 * self.variance + 0.06 * move**2
        self.last = move

    def cumulative_forecast(self, delay, horizon, remaining):
        """Sum only moves earned after execution and before the terminal mark."""
        coefficient = self.phi
        total = np.zeros_like(coefficient)
        for k in range(min(remaining, horizon + delay)):
            if k >= delay:
                total += coefficient
            coefficient = self.phi * (self.transition @ coefficient)
        return (self.probabilities @ total)[:, None] * self.last

    def features(self, local, pending, delay, *, horizon=1, remaining=None):
        """Append the three beliefs, timing, in-flight order and actionable forecast."""
        rows, assets = self.last.shape
        fields = np.empty((rows, assets, 6), dtype=np.float32)
        fields[..., :3] = self.probabilities[:, None]
        fields[..., 3] = delay
        fields[..., 4] = pending
        if horizon > 1:
            if remaining is None:
                raise ValueError("Supply remaining steps for a multi-step forecast")
            fields[..., 5] = self.cumulative_forecast(delay, horizon, remaining)
        elif delay:
            # The first move is earned by the old portfolio. Predict the second.
            coefficient = self.probabilities @ (self.phi * (self.transition @ self.phi))
            fields[..., 5] = coefficient[:, None] * self.last
        else:
            fields[..., 5] = self.forecast
        return np.concatenate((local, fields), axis=-1)


def order_filter(action, noise_probability, fixed_bps):
    """Convert a bounded PPO command to an eligible order, with a no-trade band.

    PPO optimizes the distribution of commands, before this deterministic
    execution rule. The comparison rule goes through the identical transformation.
    """
    band = np.minimum(0.8, 0.10 + 0.40 * noise_probability + 0.015 * fixed_bps)
    amount = np.maximum(0, np.abs(action) - band) / (1 - band)
    return np.sign(action) * np.minimum(1, amount)
