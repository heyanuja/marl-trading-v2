"""Paired, out-of-training evaluation. Returns are fractions of starting NAV."""

import csv
import gzip
from dataclasses import asdict, replace

import numpy as np

from .environment.market import SCENARIOS, synthetic_tape
from .environment.trading_env import MarketBatch
from .experiment import SEATS, decide

RULE, HOLD = SEATS.index("Adaptive rule"), SEATS.index("Buy & hold")


def simulate(agents, tape, config):
    """Keep path-level outcomes. Each agent acts from its own observation."""
    market = MarketBatch(tape, len(SEATS), config)
    obs = market.observe()
    peak = market.wealth
    drawdown, turnover, costs, cash, wanted, traded = (np.zeros_like(peak) for _ in range(6))
    for _ in range(tape.steps):
        obs, _, _, info = market.step(decide(agents, obs))
        peak = np.maximum(peak, market.wealth)
        drawdown = np.maximum(drawdown, 1 - market.wealth / peak)
        costs += info["cost"]
        turnover += info["turnover"]
        cash += market.cash / market.wealth
        wanted += np.abs(info["requested"]).sum(axis=-1)
        traded += np.abs(info["notional"]).sum(axis=-1)
    return {
        "return": market.wealth / config.initial_wealth - 1,
        "drawdown": drawdown,
        "turnover": turnover,
        "cost": costs / config.initial_wealth,
        "cash": cash / tape.steps,
        "unfilled": np.divide(wanted - traded, wanted, out=np.zeros_like(wanted), where=wanted > 0),
    }


def interval(values, resamples):
    """Average seeds within path first. Uncertainty is conditional on these fits."""
    means = values.mean(axis=0)
    if len(means) == 1:
        return None
    boot = means[resamples].mean(axis=1)
    return np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()


def summarize(results, seed):
    """Input arrays are [training seed, test path, seat], paired throughout."""
    returns = results["return"]
    paths = returns.shape[1]
    resamples = np.random.default_rng(seed).integers(0, paths, (1000, paths))
    output = {name: x.mean(axis=(0, 1)).tolist() for name, x in results.items()}
    output["seed_returns"] = returns.mean(axis=1).tolist()
    output["p10"] = np.quantile(returns, 0.1, axis=(0, 1)).tolist()
    for field in ("return", "vs_hold", "vs_rule", "shared_effect", "prior_effect"):
        if field in results:
            output[field + "_ci"] = interval(results[field], resamples)
    return output


def check_runs(runs, direct):
    if not runs or len({run.config.seed for run in runs}) != len(runs):
        raise ValueError("Use one or more distinct training seeds")
    reference = runs[0]
    for run in runs:
        if replace(run.config, seed=reference.config.seed) != reference.config or len(run.history) != len(
            reference.history
        ):
            raise ValueError("Match training settings and checkpoint updates across seeds")
        if not run.config.market.shared:
            raise ValueError("Benchmark requires a shared market")
    if direct is not None:
        for guided, plain in zip(runs, direct, strict=True):
            expected = replace(guided.config, ppo=replace(guided.config.ppo, prior_scale=0.0))
            if plain.config != expected or len(guided.history) != len(plain.history):
                raise ValueError("The control must match the original training except for its prior")


def benchmark(runs, paths, seed, *, direct=None, raw_path=None):
    check_runs(runs, direct)
    cfg = runs[0].config
    report = {
        "seats": list(SEATS),
        "seeds": [run.config.seed for run in runs],
        "updates": len(runs[0].history),
        "config": asdict(cfg),
        "paths": paths,
        "test_seed": seed,
        "scenarios": {},
    }
    raw = []
    for index, scenario in enumerate(SCENARIOS):
        tape = synthetic_tape([1, seed, index], cfg.steps, paths, cfg.assets, scenario)
        trials = []
        for j, run in enumerate(runs):
            data = simulate(run.agents, tape, cfg.market)
            separate = simulate(run.agents, tape, replace(cfg.market, shared=False))
            returns = data["return"]
            data["vs_hold"] = returns - returns[:, [HOLD]]
            data["vs_rule"] = returns - returns[:, [RULE]]
            data["beat_hold"] = (data["vs_hold"] > 0).astype(float)
            data["shared_effect"] = returns - separate["return"]
            if direct is not None:
                plain = simulate(direct[j].agents, tape, cfg.market)
                data["prior_effect"] = returns - plain["return"]
            trials.append(data)
        arrays = {key: np.stack([trial[key] for trial in trials]) for key in trials[0]}
        report["scenarios"][scenario] = summarize(arrays, [3, seed, index])
        if raw_path is not None:
            raw.append((scenario, arrays))
    if raw_path is not None:
        with gzip.open(raw_path, "wt", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario", "train_seed", "path", "seat", *raw[0][1]])
            for scenario, arrays in raw:
                for j, train_seed in enumerate(report["seeds"]):
                    for path in range(paths):
                        for k, seat in enumerate(SEATS):
                            values = [f"{x[j, path, k]:.10g}" for x in arrays.values()]
                            writer.writerow([scenario, train_seed, path, seat, *values])
    return report
