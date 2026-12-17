"""Match training budgets and price streams, changing one input or training mechanism."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .environment.market import SCENARIOS, synthetic_tape
from .league import REFERENCE, REGIME, Challenger, LeagueConfig
from .league_benchmark import DRAWS, TIMINGS, bootstrap_indices, resample, simulate

BASE = REFERENCE.parent / "challenger"
SEEDS = (7, 19, 43, 71, 101)
UPDATES = 240
TEST_SEED = 28061
CONTROLS = ("blind", "rolling", "no_baseline")
ARMS = ("regime", *CONTROLS, "fixed", "growth")
METRICS = ("return", "drawdown", "cost")


def configuration(arm, seed):
    cfg = LeagueConfig(seed=seed)
    if arm == "no_baseline":
        return replace(cfg, credit=0.0)
    return replace(cfg, signal=arm)


def fit(job):
    directory, arm, cfg = job
    seed = cfg.seed
    torch.set_num_threads(1)
    run = Challenger(cfg)
    for _ in range(UPDATES):
        run.train_step()
    run.save(directory / arm / f"seed-{seed}.pt")
    print(f"Fitted {arm} on seed {seed}", flush=True)


def train(directory, jobs, *, arms=CONTROLS, configure=configuration):
    tasks = []
    for arm in arms:
        (directory / arm).mkdir()
        tasks.extend((directory, arm, configure(arm, seed)) for seed in SEEDS)
    if jobs == 1:
        for task in tasks:
            fit(task)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(fit, tasks))


def load_runs(directory, *, arms=CONTROLS, configure=configuration):
    populations = []
    for seed in SEEDS:
        models = {}
        for arm in ("regime", *arms):
            folder = BASE if arm == "regime" else directory / arm
            run = Challenger.load(folder / f"seed-{seed}.pt")
            if run.config != configure(arm, seed) or len(run.history) != UPDATES:
                raise ValueError(f"Unexpected {arm} fit for seed {seed}")
            models[arm] = run
        delays = [row["delay"] for row in models["regime"].history]
        if any([row["delay"] for row in run.history] != delays for run in models.values()):
            raise ValueError(f"Unmatched delays on seed {seed}")
        populations.append(models)
    return populations


def play(populations, tape, delay):
    """Columns are separate markets, except Growth trades alongside the original Regime PPO."""
    groups = []
    for runs in populations:
        original = simulate(runs["regime"], tape, delay)
        records = {"regime": original}
        for arm in CONTROLS:
            records[arm] = simulate(runs[arm], tape, delay)
        records["fixed"] = simulate(runs["regime"], tape, delay, fixed_rule=True)
        records["growth"] = original
        # [paths, arms, metrics]
        groups.append(
            np.stack(
                [
                    np.column_stack(
                        [records[arm][metric][:, 0 if arm == "growth" else REGIME] for metric in METRICS]
                    )
                    for arm in ARMS
                ],
                axis=1,
            )
        )
    return np.stack(groups)


def estimate(sample, indices):
    """Each bootstrap draw resamples whole paths after pairing and averaging seeds."""
    returns = sample[..., 0]
    gaps = returns[..., [0]] - returns
    return sample.mean(axis=1), resample(gaps, indices)


def combine(strata):
    seed_means = np.mean([row[0] for row in strata], axis=0)
    seed_gaps = seed_means[:, [0], 0] - seed_means[:, :, 0]
    draws = np.mean([row[1] for row in strata], axis=0)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    means = seed_means.mean(axis=0)
    result = {}
    for i, name in enumerate(ARMS):
        fields = dict(zip(METRICS, means[i].tolist(), strict=True))
        fields["seed_returns"] = seed_means[:, i, 0].tolist()
        if i:
            fields.update(
                gap=seed_gaps[:, i].mean().item(),
                gap_ci=intervals[:, i].tolist(),
                seed_gaps=seed_gaps[:, i].tolist(),
            )
        result[name] = fields
    return result


def study(populations, paths=1024, draws=DRAWS, log=print):
    if paths < 2:
        raise ValueError("Use at least two paths per scenario")
    seeds = [runs["regime"].config.seed for runs in populations]
    report = dict(
        seeds=seeds,
        updates=len(populations[0]["regime"].history),
        test_seed=TEST_SEED,
        paths=paths,
        resamples=draws,
        steps=populations[0]["regime"].config.steps,
    )
    for delay, timing in enumerate(TIMINGS):
        main, balanced = [], []
        scenarios = {}
        for j, name in enumerate(SCENARIOS):
            log(f"Evaluating {timing} · {name}")
            stream = [15, TEST_SEED, j]
            tape = synthetic_tape(stream, report["steps"], paths, 3, name)
            ix = bootstrap_indices(paths, draws, [16, TEST_SEED, j])
            sample = play(populations, tape, delay)
            row = estimate(sample, ix)
            main.append(row)
            scenarios[name] = combine([row])
            if name == "shock":
                other = synthetic_tape(stream, report["steps"], paths, 3, name, event="rally")
                np.testing.assert_array_equal(tape.depth, other.depth)
                mask = np.arange(tape.steps + 1)[:, None] < tape.event_steps
                np.testing.assert_array_equal(tape.prices[mask], other.prices[mask])
                rally = play(populations, other, delay)
                scenarios["rally"] = combine([estimate(rally, ix)])
                row = estimate((sample + rally) / 2, ix)
            balanced.append(row)
        report[timing] = dict(balanced=combine(balanced), crash=combine(main), scenarios=scenarios)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for results")
    parser.add_argument("--from-run", type=Path, help="Use fitted controls instead of training them")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel training processes")
    parser.add_argument("--paths", type=int, default=1024, help="Synthetic paths per scenario")
    args = parser.parse_args()
    if args.out.exists() or args.jobs < 1 or args.paths < 2:
        parser.error("Use a fresh output directory, positive jobs and at least two paths")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    if not args.from_run:
        train(args.out, args.jobs)
    runs = load_runs(args.from_run or args.out)
    result = study(runs, args.paths)
    with (args.out / "summary.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    for name, row in result["delayed"]["balanced"].items():
        print(f"{name:<14}  return {row['return']:+.2%}  drawdown {row['drawdown']:.2%}")


if __name__ == "__main__":
    main()
