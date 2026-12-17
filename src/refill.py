"""Matched forecasts and liquidity training under partial book replenishment."""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .environment.market import SCENARIOS, synthetic_tape
from .league import REGIME, LeagueConfig
from .league_benchmark import DRAWS, TIMINGS, bootstrap_indices, resample, simulate
from .retraining import SEEDS, UPDATES, load_runs, train

CONDITIONS = ("horizon", "forecast_only", "refill_only")
ARMS = (*CONDITIONS, "regime", "fixed", "long_fixed", "hold")
METRICS = ("return", "drawdown", "cost", "turnover", "cash")
TEST_SEED = 73933
SPEEDS = {"full": 1.0, "slow": 0.25}


def configuration(arm, seed):
    if arm not in (*CONDITIONS, "regime"):
        raise ValueError("Unknown refill training condition")
    return LeagueConfig(
        seed=seed,
        horizon=4 if arm in ("horizon", "forecast_only") else 1,
        mixed_refill=arm in ("horizon", "refill_only"),
    )


def load_conditions(directory):
    return load_runs(directory, arms=CONDITIONS, configure=configuration)


@dataclass(frozen=True)
class Design:
    arms: tuple[str, ...]
    namespace: int
    seed: int
    run_trials: Callable


def refill_trials(fits, tape, delay, refill):
    trials = {key: simulate(fits[key], tape, delay, refill=refill) for key in (*CONDITIONS, "regime")}
    trials["fixed"] = simulate(fits["regime"], tape, delay, fixed_rule=True, refill=refill)
    trials["long_fixed"] = simulate(fits["horizon"], tape, delay, fixed_rule=True, refill=refill)
    trials["hold"] = trials["regime"]
    return trials


REFILL = Design(ARMS, 17, TEST_SEED, refill_trials)


def play(populations, tape, delay, refill, design=REFILL):
    """One auction per policy, except the passive account in the original market."""
    result = []
    for fits in populations:
        trials = design.run_trials(fits, tape, delay, refill)
        result.append(
            np.stack(
                [
                    np.column_stack(
                        [trials[key][metric][:, 5 if key == "hold" else REGIME] for metric in METRICS]
                    )
                    for key in design.arms
                ],
                axis=1,
            )
        )
    return np.stack(result)


def estimate(data, indices):
    """Pair each policy with the first policy on the same fit, path, timing and depth quotes."""
    net = data[..., 0]
    score = net - 0.2 * data[..., 1]
    gaps = np.concatenate([v[..., [0]] - v for v in (net, score)], axis=-1)
    return data.mean(axis=1), resample(gaps, indices)


def summarize(strata, arms=ARMS):
    seeds = np.mean([x[0] for x in strata], axis=0)
    draws = np.mean([x[1] for x in strata], axis=0)
    bounds = np.quantile(draws, [0.025, 0.975], axis=0).T
    table = {}
    for k, key in enumerate(arms):
        values = seeds[:, k]
        row = dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True))
        row["seed_returns"] = values[:, 0].tolist()
        row["score"] = row["return"] - 0.2 * row["drawdown"]
        row["seed_scores"] = (values[:, 0] - 0.2 * values[:, 1]).tolist()
        if k:
            diff = seeds[:, 0] - values
            row["gap"] = float(diff[:, 0].mean())
            row["gap_ci"] = bounds[k].tolist()
            row["seed_gaps"] = diff[:, 0].tolist()
            row["score_gap"] = float((diff[:, 0] - 0.2 * diff[:, 1]).mean())
            row["score_gap_ci"] = bounds[len(arms) + k].tolist()
        table[key] = row
    return table


def evaluate(populations, paths, draws, delay, refill, trials=None, log=print, *, design=REFILL):
    if paths < 2 or draws < 1:
        raise ValueError("Use at least two paths and a positive number of bootstrap draws")
    steps = populations[0]["regime"].config.steps
    subsets, strata = {}, []
    for j, name in enumerate(SCENARIOS):
        log(f"Testing {TIMINGS[delay]} · refill {refill:.0%} · {name}")
        stream = [design.namespace, design.seed, j]
        tape = synthetic_tape(stream, steps, paths, 3, name)
        data = play(populations, tape, delay, refill, design)
        if name == "shock":
            upward = synthetic_tape(stream, steps, paths, 3, name, event="rally")
            np.testing.assert_array_equal(tape.depth, upward.depth)
            data = (data + play(populations, upward, delay, refill, design)) / 2
        if trials is not None:
            trials[name] = data
        sample = estimate(data, bootstrap_indices(paths, draws, [design.namespace + 1, design.seed, j]))
        subsets[name] = summarize([sample], design.arms)
        strata.append(sample)
    return {"overall": summarize(strata, design.arms), "scenarios": subsets}


def evaluate_condition(job):
    directory, paths, draws, delay, speed, archives, design = job
    torch.set_num_threads(1)
    populations = load_conditions(directory)
    trials = {} if archives else None
    stats = evaluate(
        populations,
        paths,
        draws,
        delay,
        SPEEDS[speed],
        trials,
        log=lambda s: print(s, flush=True),
        design=design,
    )
    if archives:
        with (archives / f"{TIMINGS[delay]}-{speed}.npz").open("xb") as handle:
            np.savez_compressed(handle, seeds=SEEDS, arms=design.arms, metrics=METRICS, **trials)
    return stats


def report(directory, paths, jobs, archives=None, draws=DRAWS, *, design=REFILL):
    settings = [(delay, speed) for delay in range(2) for speed in SPEEDS]
    tasks = [(directory, paths, draws, delay, speed, archives, design) for delay, speed in settings]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as executor:
            tables = list(executor.map(evaluate_condition, tasks))
    else:
        tables = list(map(evaluate_condition, tasks))
    out = dict(
        seeds=list(SEEDS),
        updates=UPDATES,
        steps=96,
        paths=paths,
        resamples=draws,
        test_seed=design.seed,
        refill=SPEEDS,
        timing={},
        primary="delayed/slow",
    )
    for (delay, speed), table in zip(settings, tables, strict=True):
        out["timing"].setdefault(TIMINGS[delay], {})[speed] = table
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for fits and results")
    parser.add_argument("--from-run", type=Path, help="Evaluate a directory of trained conditions")
    parser.add_argument("--paths", type=int, default=1024, help="Number of paths per scenario")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CPU processes")
    parser.add_argument("--trials", action="store_true", help="Save paired path outcomes in NumPy archives")
    args = parser.parse_args()
    if args.jobs < 1 or args.paths < 2 or args.out.exists():
        parser.error("Choose a fresh directory, positive jobs and at least two paths")
    args.out.mkdir(parents=True)
    if not args.from_run:
        train(args.out, args.jobs, arms=CONDITIONS, configure=configuration)
    summary = report(args.from_run or args.out, args.paths, args.jobs, args.out if args.trials else None)
    with (args.out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for key, row in summary["timing"]["delayed"]["slow"]["overall"].items():
        print(f"{key:<14} net return {row['return']:+.2%}  max drawdown {row['drawdown']:.2%}")


if __name__ == "__main__":
    main()
