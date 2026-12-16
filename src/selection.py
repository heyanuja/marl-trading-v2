"""Reproduce the seed-7 development sweep, independently of both test sets."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

from .agents.ppo_agent import PPOConfig
from .environment.market import SCENARIOS, synthetic_tape
from .league import REGIME, Challenger, LeagueConfig
from .league_benchmark import simulate

# Exploratory sequence. G and H isolate an actor-only credit baseline in C and F.
CANDIDATES = {
    # penalty, probability of delay, prior scale, inventory baseline weight
    "A": (0.00, 0.30, 3.0, 0.0),
    "B": (0.16, 0.30, 3.0, 0.0),
    "C": (0.25, 0.45, 5.0, 0.0),
    "D": (0.32, 0.50, 2.2, 0.0),
    "E": (0.30, 0.50, 8.0, 0.0),
    "F": (0.18, 0.50, 6.0, 0.0),
    "G": (0.25, 0.45, 5.0, 0.9),
    "H": (0.18, 0.50, 6.0, 0.9),
}
BUDGETS = (240, 480)


def candidate(name):
    risk, lag, prior, credit = CANDIDATES[name]
    return LeagueConfig(
        seed=7,
        risk=risk,
        lag_probability=lag,
        credit=credit,
        ppo=PPOConfig(prior_scale=prior, entropy=0.002),
    )


def score(run, paths=192):
    """Equal weight for each timing and scenario. Use only fresh development draws."""
    if run.config.seed != 7:
        raise ValueError("Development is restricted to seed 7")
    table = []
    for delay in (0, 1):
        rows = []
        for j, scenario in enumerate(SCENARIOS):
            tape = synthetic_tape([9, 337, j], 96, paths, 3, scenario)
            stats = simulate(run, tape, delay)
            rows.append([stats[key][:, REGIME].mean() for key in ("return", "drawdown")])
        table.append(np.mean(rows, axis=0))
    net, drawdown = np.mean(table, axis=0)
    return [*np.ravel(table), net - 0.2 * drawdown]


def fit(name):
    run = Challenger(candidate(name))
    for i in range(1, max(BUDGETS) + 1):
        run.train_step()
        if i in BUDGETS:
            yield run


def sweep(output, generator=fit):
    """Generator can alternatively stream already saved development checkpoints."""
    torch.set_num_threads(1)
    with Path(output).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "variant",
                "updates",
                "penalty",
                "lag_probability",
                "prior",
                "credit",
                "immediate_return",
                "immediate_drawdown",
                "delayed_return",
                "delayed_drawdown",
                "score",
            ]
        )
        for name in CANDIDATES:
            for budget, run in zip(BUDGETS, generator(name), strict=True):
                if run.config != candidate(name) or len(run.history) != budget:
                    raise ValueError("Unexpected pilot configuration")
                results = score(run)
                writer.writerow([name, budget, *CANDIDATES[name], *(f"{x:.10f}" for x in results)])
                handle.flush()
                print(f"Variant {name}, update {budget}, score {results[-1]:+.3%}", flush=True)


if __name__ == "__main__":
    sweep(sys.argv[1])
