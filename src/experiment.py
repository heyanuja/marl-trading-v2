"""Train the two PPO traders in the same auctions as the benchmark strategies."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .agents.models import peer_features
from .agents.ppo_agent import DEFAULT_PPO, PPOAgent, PPOConfig
from .environment.market import synthetic_tape
from .environment.trading_env import STANDARD, Feature, MarketBatch, MarketConfig

SEATS = ("Growth PPO", "Defensive PPO", "Momentum", "Contrarian", "Adaptive rule", "Buy & hold")
LEARNERS = 2
FORMAT = 2


@dataclass(frozen=True)
class Training:
    seed: int = 7
    steps: int = 96
    markets: int = 32
    assets: int = 3
    downside: float = 0.65
    market: MarketConfig = STANDARD
    ppo: PPOConfig = DEFAULT_PPO

    def __post_init__(self):
        if not 0 <= self.seed < 2**32 or min(self.steps, self.markets, self.assets) < 1:
            raise ValueError("Use a 32-bit nonnegative seed and positive dimensions")
        if not 0 <= self.downside < np.inf:
            raise ValueError("Downside penalty must be finite and nonnegative")


def orders(obs, learned):
    """Two policy orders and three fixed rules plus the passive endowment."""
    actions = np.zeros(obs.shape[:-1], dtype=np.float64)
    actions[:, :LEARNERS] = learned
    # Both rules trade the same fraction of NAV from the same public signal.
    signal = np.tanh(obs[:, 2, :, Feature.FAST])
    actions[:, 2] = signal
    actions[:, 3] = -signal
    actions[:, 4] = np.tanh(2 * obs[:, 4, :, Feature.FORECAST])
    return actions


@torch.no_grad()
def decide(agents, obs):
    inputs = torch.from_numpy(obs)
    learned = [agent.act(inputs[:, seat]).numpy() for seat, agent in enumerate(agents)]
    return orders(obs, np.stack(learned, axis=1))


class Experiment:
    def __init__(self, config: Training):
        self.config = config
        torch.manual_seed(config.seed)
        self.agents = [PPOAgent(config.ppo) for _ in range(LEARNERS)]
        self.history = []
        self.rng_state = torch.get_rng_state()

    def train_step(self):
        """One complete on-policy batch, with no update until all markets finish."""
        cfg = self.config
        index = len(self.history)
        torch.set_rng_state(self.rng_state)
        tape = synthetic_tape([0, cfg.seed, index], cfg.steps, cfg.markets, cfg.assets, "train")
        market = MarketBatch(tape, len(SEATS), cfg.market)
        obs = market.observe()
        observations, samples, logps, rewards = [], [], [], []
        for _ in range(cfg.steps):
            inputs = torch.from_numpy(obs)
            draws = [a.sample(inputs[:, i]) for i, a in enumerate(self.agents)]
            latent, logp = (torch.stack(x, dim=1) for x in zip(*draws, strict=True))
            observations.append(inputs)
            samples.append(latent)
            logps.append(logp)
            obs, reward, _, _ = market.step(orders(obs, latent.tanh().numpy()))
            rewards.append(reward[:, :LEARNERS])

        states = torch.stack(observations)
        z = torch.stack(samples)
        previous = torch.stack(logps)
        utility = torch.tensor(np.array(rewards), dtype=torch.float32)
        # Only the learning objective changes. All reported returns use actual NAV.
        utility[..., 1] -= cfg.downside * utility[..., 1].clamp(max=0).square()
        diagnostics = []
        for i, agent in enumerate(self.agents):
            peers = peer_features(states.flatten(0, 1), i).unflatten(0, (cfg.steps, cfg.markets))
            diagnostics.append(
                agent.update(states[:, :, i], peers, z[:, :, i], previous[:, :, i], utility[:, :, i])
            )
        self.rng_state = torch.get_rng_state()
        result = {
            "update": index + 1,
            "returns": (market.wealth.mean(axis=0) / cfg.market.initial_wealth - 1).tolist(),
            "diagnostics": diagnostics,
        }
        self.history.append(result)
        return result

    def save(self, path):
        state = {
            "format": FORMAT,
            "config": asdict(self.config),
            "models": [a.model.state_dict() for a in self.agents],
            "optimizers": [a.optimizer.state_dict() for a in self.agents],
            "history": self.history,
            "rng": self.rng_state,
        }
        torch.save(state, Path(path))

    @classmethod
    def load(cls, path):
        state = torch.load(Path(path), weights_only=True, map_location="cpu")
        if state["format"] != FORMAT:
            raise ValueError("Unsupported checkpoint format")
        cfg = state["config"]
        cfg["market"] = MarketConfig(**cfg["market"])
        cfg["ppo"] = PPOConfig(**cfg["ppo"])
        experiment = cls(Training(**cfg))
        for agent, model, optimizer in zip(
            experiment.agents, state["models"], state["optimizers"], strict=True
        ):
            agent.model.load_state_dict(model)
            agent.optimizer.load_state_dict(optimizer)
        experiment.history = state["history"]
        experiment.rng_state = state["rng"]
        return experiment
