"""Mix two frozen policies using current state probabilities, with matched constant controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .environment.market import SCENARIOS, synthetic_tape
from .league_benchmark import simulate
from .refill import Design, load_conditions, play, report
from .retraining import SEEDS

FITS = Path(__file__).resolve().parents[1] / "examples" / "refill"
SEED = 5897
CANDIDATES = ("trend", "direction", "nonreversal", "0", "0.25", "0.5", "0.75", "1")
ARMS = ("adaptive", "constant", "regime", "horizon", "fixed", "hold")


def horizon_weight(probabilities, method):
    trend, reversal = probabilities[:, [2]], probabilities[:, [0]]
    if method == "trend":
        return trend
    if method == "direction":
        return trend / (trend + reversal)
    if method == "nonreversal":
        return 1 - reversal
    if method in CANDIDATES[3:]:
        return float(method)
    raise ValueError("Unknown mixture weight")


def mixture(fits, method):
    """Both actors see the same actual account, pending orders and public history."""
    short, long = fits["regime"].agent, fits["horizon"].agent

    def command(local, forecast, probabilities):
        extended = local.copy()
        extended[..., -1] = forecast
        a = short.act(torch.from_numpy(local)).numpy()
        b = long.act(torch.from_numpy(extended)).numpy()
        weight = horizon_weight(probabilities, method)
        return a * (1 - weight) + b * weight

    return command


def selection_trials(fits, tape, delay, refill):
    return {
        name: simulate(fits["regime"], tape, delay, refill=refill, mixture=mixture(fits, name))
        for name in CANDIDATES
    }


def test_trials(fits, tape, delay, refill):
    trials = {
        key: simulate(fits["regime"], tape, delay, refill=refill, mixture=mixture(fits, method))
        for key, method in (("adaptive", "direction"), ("constant", "0.5"))
    }
    for key in ("regime", "horizon"):
        trials[key] = simulate(fits[key], tape, delay, refill=refill)
    trials["fixed"] = simulate(fits["regime"], tape, delay, refill=refill, fixed_rule=True)
    trials["hold"] = trials["regime"]
    return trials


DEVELOPMENT = Design(CANDIDATES, 19, SEED, selection_trials)
BLEND = Design(ARMS, 20, SEED, test_trials)


def development(directory):
    """Reproduce selection without opening any held-out results."""
    populations = load_conditions(directory)
    scenarios = []
    for j, name in enumerate(SCENARIOS):
        events = ("crash", "rally") if name == "shock" else ("crash",)
        scores = []
        for event in events:
            tape = synthetic_tape([DEVELOPMENT.namespace, SEED, j], 96, 128, 3, name, event=event)
            data = play(populations, tape, 1, 0.25, DEVELOPMENT)
            scores.append(data.mean(axis=(0, 1))[:, :2])
        scenarios.append(np.mean(scores, axis=0))
    candidates = {}
    for key, (net, dd) in zip(CANDIDATES, np.mean(scenarios, axis=0), strict=True):
        candidates[key] = {"return": float(net), "drawdown": float(dd), "score": float(net - 0.2 * dd)}
    return dict(paths=128, seeds=list(SEEDS), stream=[19, SEED], candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New folder for results")
    parser.add_argument("--from-run", type=Path, default=FITS, help="Directory of fitted refill conditions")
    parser.add_argument("--development", action="store_true", help="Reproduce the development screen only")
    parser.add_argument("--trials", action="store_true", help="Retain paired test outcomes as NumPy archives")
    parser.add_argument("--paths", type=int, default=1024, help="Test paths per scenario")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel processes for evaluation")
    args = parser.parse_args()
    if args.out.exists() or args.jobs < 1 or args.paths < 2:
        parser.error("Choose a fresh directory, positive jobs and at least two paths")
    if args.development and (args.trials or args.paths != 1024 or args.jobs != 1):
        parser.error("The development screen uses the fixed 128 paths per scenario on a single process")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    if args.development:
        result = development(args.from_run)
        filename = "development.json"
    else:
        result = report(args.from_run, args.paths, args.jobs, args.out if args.trials else None, design=BLEND)
        result["endpoint"] = "adaptive_minus_constant_score"
        filename = "summary.json"
        for key, row in result["timing"]["delayed"]["slow"]["overall"].items():
            print(f"{key:<14} net return {row['return']:+.2%}  score {row['score']:+.2%}")
    with (args.out / filename).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
