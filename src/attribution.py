"""Exploratory, exact decomposition of the frozen challenger comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .environment.market import SCENARIOS, synthetic_tape
from .history import read_industries
from .league import REFERENCE, REGIME, Challenger
from .league_benchmark import TIMINGS, bootstrap_indices, resample, simulate

EXAMPLE = REFERENCE.parent / "challenger"
COMPARISONS = ("hold", "growth", "fixed")
PARTS = ("exposure", "timing", "selection", "cost", "total")


def components(run, tape, delay, fixed=False):
    """Accumulate P&L from the post-auction inventory, before knowing each next move."""
    size = (tape.prices.shape[1], REGIME + 1)
    exposure, general, selection = (np.zeros(size) for _ in range(3))
    index_return = np.zeros(size[0])

    def record(book, old_mid):
        weights = book.units * old_mid / book.config.initial_wealth
        returns = book.mid / old_mid - 1
        market = returns.mean(axis=-1)
        total = weights.sum(axis=-1)
        exposure[:] += total / tape.steps
        general[:] += total * market
        selection[:] += (weights * (returns - market[..., None])).sum(axis=-1)
        index_return[:] += market[:, 0]

    stats = simulate(run, tape, delay, fixed_rule=fixed, record=record)
    net, cost = stats["return"], stats["cost"]
    np.testing.assert_allclose(general + selection - cost, net, rtol=0, atol=2e-11)
    return np.stack([exposure, general, selection, -cost, net], axis=-1), index_return


def paired(runs, tape, delay):
    """Each row holds all terms required to re-estimate the decomposition."""
    rows = []
    for run in runs:
        group, index = components(run, tape, delay)
        control, _ = components(run, tape, delay, fixed=True)
        reference = np.stack([group[:, 5], group[:, 0], control[:, REGIME]], axis=1)
        gaps = group[:, [REGIME]] - reference
        rows.append(np.column_stack([index, gaps.reshape(len(index), -1)]))
    return np.stack(rows)


def split(table):
    """Recompute average exposure separately for each bootstrap draw."""
    values = table[..., 1:].reshape(*table.shape[:-1], len(COMPARISONS), len(PARTS)).copy()
    values[..., 0] *= table[..., [0]]
    values[..., 1] -= values[..., 0]
    np.testing.assert_allclose(values[..., :-1].sum(axis=-1), values[..., -1], rtol=0, atol=2e-11)
    return values


def summarize(groups, samples):
    average = split(np.mean([g.mean(axis=(0, 1)) for g in groups], axis=0))
    draws = np.mean([resample(g, idx) for g, idx in zip(groups, samples, strict=True)], axis=0)
    bounds = np.quantile(split(draws), [0.025, 0.975], axis=0).transpose(1, 2, 0)
    return {
        name: {"mean": values.tolist(), "ci": ci.tolist()}
        for name, values, ci in zip(COMPARISONS, average, bounds, strict=True)
    }


def verify(results, reference):
    for timing in TIMINGS:
        row = reference[timing]
        gaps = row["vs_seat"][5], row["vs_seat"][0], row["learned_effect"][0]
        for name, expected in zip(COMPARISONS, gaps, strict=True):
            if not np.isclose(results[timing][name]["mean"][-1], expected, atol=1e-10, rtol=0):
                raise ValueError("Recomputed gap does not match the frozen report")


def decompose(runs, study, history=None, log=print):
    """Keep the block and path draws identical to the primary comparisons."""
    n, seed, draws = study["paths"], study["test_seed"], study["resamples"]
    cfg = runs[0].config
    output = {"parts": list(PARTS), "scenarios": {}}
    groups, samples = [], []
    for j, scenario in enumerate(SCENARIOS):
        log(f"Attributing {scenario}")
        tape = synthetic_tape([12, seed, j], cfg.steps, n, cfg.assets, scenario)
        data = {t: paired(runs, tape, i) for i, t in enumerate(TIMINGS)}
        index = bootstrap_indices(n, draws, [13, seed, j])
        result = {t: summarize([g], [index]) for t, g in data.items()}
        verify(result, study["scenarios"][scenario])
        output["scenarios"][scenario] = result
        groups.append(data)
        samples.append(index)
    output["synthetic"] = {t: summarize([g[t] for g in groups], samples) for t in TIMINGS}
    verify(output["synthetic"], study["synthetic"])
    if history is not None:
        log("Attributing historical windows")
        tape, source = read_industries(history, steps=cfg.steps)
        if source["csv_sha256"] != study["provenance"]["csv_sha256"]:
            raise ValueError("Use the same source vintage as the supplied study")
        index = bootstrap_indices(source["blocks"], draws, [13, seed, len(SCENARIOS)], block=4)
        output["historical"] = {t: summarize([paired(runs, tape, i)], [index]) for i, t in enumerate(TIMINGS)}
        verify(output["historical"], study["historical"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=EXAMPLE, help="challenger result directory")
    parser.add_argument("--history", type=Path, help="local archive used to generate the study")
    parser.add_argument("--out", type=Path, required=True, help="new JSON file for aggregate results")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    torch.set_num_threads(1)
    study = json.loads((args.study / "summary.json").read_text())
    runs = [Challenger.load(args.study / f"seed-{seed}.pt") for seed in study["seeds"]]
    output = decompose(runs, study, args.history)
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
