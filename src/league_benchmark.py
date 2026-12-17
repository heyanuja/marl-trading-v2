"""Paired tests of the new seat, its fixed rule, the auction and execution delay."""

import csv
import gzip
from dataclasses import asdict, replace

import numpy as np
import torch

from .environment.market import SCENARIOS, synthetic_tape
from .environment.trading_env import STANDARD
from .history import read_industries
from .league import PLAYERS, REGIME, Match

TEST_SEED = 84621
TIMINGS = ("immediate", "delayed")
DRAWS = 2_000


def simulate(
    run,
    tape,
    delay,
    *,
    crossing=True,
    fixed_rule=False,
    config=STANDARD,
    record=None,
    refill=1.0,
    mixture=None,
):
    """Evaluate one population on all paths. Figures use realized amounts after costs."""
    match = Match(
        tape,
        config,
        delay=delay,
        crossing=crossing,
        signal=run.config.signal,
        refill=refill,
        horizon=run.config.horizon,
    )
    book = match.book
    peak = book.wealth
    drawdown, turnover, cost, cash, traded, matched, idle = (np.zeros_like(peak) for _ in range(7))
    for _ in range(tape.steps):
        local = match.inputs()
        if mixture is not None:
            if fixed_rule or match.horizon != 1 or match.signal != "regime":
                raise ValueError("A policy mixture must start with the single-move Regime PPO")
            forecast = match.filter.cumulative_forecast(delay, 4, tape.steps - book.t)
            command = mixture(local, forecast, match.filter.probabilities)
        elif fixed_rule:
            command = np.tanh(run.config.ppo.prior_scale * local[..., -1])
        else:
            command = run.agent.act(torch.from_numpy(local)).numpy()
        old_mid = book.mid
        _, info = match.advance(run.reference.agents, command)
        if record is not None:
            record(book, old_mid)
        peak = np.maximum(peak, book.wealth)
        drawdown = np.maximum(drawdown, 1 - book.wealth / peak)
        cash += book.cash / book.wealth
        turnover += info["turnover"]
        cost += info["cost"]
        traded += np.abs(info["notional"]).sum(axis=-1)
        matched += np.abs(info["crossed"]).sum(axis=-1)
        idle += info["turnover"] < 1e-12
    return {
        "return": book.wealth / config.initial_wealth - 1,
        "drawdown": drawdown,
        "turnover": turnover,
        "cost": cost / config.initial_wealth,
        "cash": cash / tape.steps,
        "traded": traded,
        "matched": matched,
        "idle": idle / tape.steps,
    }


def evaluate(runs, tape):
    """The rule and outside-only book are interventions on separate replays."""
    results = {}
    for delay, timing in enumerate(TIMINGS):
        rows = []
        for run in runs:
            trial = simulate(run, tape, delay)
            fixed = simulate(run, tape, delay, fixed_rule=True)
            external = simulate(run, tape, delay, crossing=False)
            trial["vs_seat"] = trial["return"][:, [REGIME]] - trial["return"]
            trial["rule_return"] = fixed["return"][:, [REGIME]]
            trial["rule_drawdown"] = fixed["drawdown"][:, [REGIME]]
            trial["learned_effect"] = trial["return"][:, [REGIME]] - trial["rule_return"]
            trial["auction_effect"] = trial["return"] - external["return"]
            trial["cost_saving"] = external["cost"] - trial["cost"]
            rows.append(trial)
        results[timing] = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    results["delayed"]["delay_effect"] = results["delayed"]["return"] - results["immediate"]["return"]
    return results


def bootstrap_indices(paths, draws, seed, block=1):
    """Circular moving blocks for ordered windows. IID draws when block = 1."""
    if min(paths, draws, block) < 1:
        raise ValueError("Require positive path, resample and block counts")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, paths, (draws, (paths + block - 1) // block), dtype=np.int32)
    if block == 1:
        return starts
    sequence = starts[:, :, None] + np.arange(block, dtype=np.int32)
    return sequence.reshape(draws, -1)[:, :paths] % paths


def resample(values, indices):
    """Avoid counting repeated evaluations of a path as independent observations."""
    paths = values.mean(axis=0)
    result = np.empty((len(indices), paths.shape[-1]))
    for start in range(0, len(indices), 64):
        chunk = indices[start : start + 64]
        result[start : start + len(chunk)] = paths[chunk].mean(axis=1)
    return result


def summarize(groups, samples):
    """Pool equal-size strata and keep every bootstrap draw stratified as well."""
    pooled = {k: np.concatenate([g[k] for g in groups], axis=1) for k in groups[0]}
    result = {k: v.mean(axis=(0, 1)).tolist() for k, v in pooled.items()}
    matched, traded = np.array(result.pop("matched")), np.array(result.pop("traded"))
    result["cross_share"] = np.divide(matched, traded, out=np.zeros_like(traded), where=traded > 0).tolist()
    result["market_cross_share"] = float(matched.sum() / traded.sum()) if traded.sum() else 0
    result["p10"] = np.quantile(pooled["return"], 0.10, axis=(0, 1)).tolist()
    result["seed_returns"] = pooled["return"].mean(axis=1).tolist()
    result["beat_seat"] = (pooled["vs_seat"] > 0).mean(axis=(0, 1)).tolist()
    result["seed_learned_effect"] = pooled["learned_effect"].mean(axis=1).ravel().tolist()
    for key in ("return", "vs_seat", "learned_effect", "auction_effect", "cost_saving", "delay_effect"):
        if key not in pooled:
            continue
        if groups[0][key].shape[1] < 2:
            result[key + "_ci"] = None
            continue
        draws = [resample(g[key], idx) for g, idx in zip(groups, samples, strict=True)]
        result[key + "_ci"] = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0).T.tolist()
    return result


def _save_trials(filename, results, seeds):
    """Write synthetic trials only. A row corresponds to one population and path."""
    with gzip.open(filename, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        data = next(iter(results.values()))["delayed"]
        fields = [k for k in data if k != "delay_effect"]
        cols = [f"{k}_{i}" for k in fields for i in range(data[k].shape[-1])]
        writer.writerow(["scenario", "timing", "seed", "path", *cols])
        for scenario, group in results.items():
            for timing, outcomes in group.items():
                for i, seed in enumerate(seeds):
                    rows = np.concatenate([outcomes[k][i] for k in fields], axis=1)
                    for p, values in enumerate(rows):
                        writer.writerow([scenario, timing, seed, p, *values])


def benchmark(runs, paths=1024, seed=TEST_SEED, *, history=None, raw_path=None, draws=DRAWS, log=None):
    """Build an aggregate report. Historical returns and block outcomes stay in memory."""
    if not runs or len({r.config.seed for r in runs}) != len(runs):
        raise ValueError("Use one or more distinct training seeds")
    first = runs[0]
    cfg = first.config
    if any(replace(r.config, seed=cfg.seed) != cfg or len(r.history) != len(first.history) for r in runs):
        raise ValueError("All seeds must use the same configuration and training budget")
    report = {
        "seats": list(PLAYERS),
        "seeds": [r.config.seed for r in runs],
        "updates": len(first.history),
        "opponent_updates": [len(r.reference.history) for r in runs],
        "training": asdict(cfg),
        "market": asdict(STANDARD),
        "paths": paths,
        "test_seed": seed,
        "resamples": draws,
        "scenarios": {},
    }
    groups, samples = {}, []
    for j, name in enumerate(SCENARIOS):
        if log:
            log(f"Evaluating {name} on {paths:,} synthetic paths")
        tape = synthetic_tape([12, seed, j], cfg.steps, paths, cfg.assets, name)
        group = groups[name] = evaluate(runs, tape)
        idx = bootstrap_indices(paths, draws, [13, seed, j])
        samples.append(idx)
        report["scenarios"][name] = {t: summarize([group[t]], [idx]) for t in TIMINGS}

    report["synthetic"] = {t: summarize([g[t] for g in groups.values()], samples) for t in TIMINGS}
    if raw_path is not None:
        _save_trials(raw_path, groups, report["seeds"])
    if history is not None:
        tape, provenance = read_industries(history, steps=cfg.steps)
        provenance["bootstrap_block"] = 4
        report["provenance"] = provenance
        if log:
            log(f"Evaluating {provenance['blocks']} disjoint historical windows")
        group = evaluate(runs, tape)
        idx = bootstrap_indices(provenance["blocks"], draws, [13, seed, len(SCENARIOS)], block=4)
        report["historical"] = {t: summarize([group[t]], [idx]) for t in TIMINGS}
    return report
