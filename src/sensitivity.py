"""Follow-up to the fixed study. No training and no historical trial exports."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .attribution import EXAMPLE
from .environment.market import EVENTS, SCENARIOS, synthetic_tape
from .environment.trading_env import Feature
from .history import read_industries
from .league import REGIME, Challenger, Match
from .league_benchmark import TIMINGS, bootstrap_indices, resample

COLUMNS = ("regime", "growth", "fixed", "adaptive_horizon", "blind")
MIXES = ("crash", "no_event_paths", "neutral", "rally", "symmetric")


def adjusted_rule(local, delay):
    """Apply the adaptive rule's public AR coefficient a second time under latency."""
    forecast = local[..., Feature.FORECAST]
    if delay:
        move = local[..., Feature.RETURN]
        coef = np.divide(forecast, move, out=np.zeros_like(move), where=move != 0)
        forecast = np.clip(coef, -1, 1) * forecast
    return np.tanh(2 * forecast)


def play(run, tape, delay, arm):
    """The intervention affects only seat seven, before the latency queue."""
    match = Match(tape, delay=delay)
    book = match.book
    before = None
    if tape.event_steps is not None:
        before = np.empty((*book.shape[:2], book.assets + 1))
    for _ in range(tape.steps):
        if arm == "adaptive_horizon":
            match.submit(run.reference.agents, adjusted_rule(match.obs[:, REGIME], delay))
        else:
            local = match.inputs()
            if arm == "blind":
                local[..., -3:-1] = 0
                local[..., -1] = match.filter.forecast
            if arm == "fixed":
                command = np.tanh(local[..., -1] * run.config.ppo.prior_scale)
            elif arm in ("regime", "blind"):
                command = run.agent.act(torch.from_numpy(local)).numpy()
            else:
                raise ValueError("Unknown intervention")
            match.advance(run.reference.agents, command)
        if before is not None:
            selected = tape.event_steps == book.t
            before[selected, :, 0] = book.cash[selected]
            before[selected, :, 1:] = book.units[selected]
    return book.wealth / book.config.initial_wealth - 1, before


def test_group(runs, tape, delay, pre_event=None):
    """Build paired seed-by-path outcomes and check all pre-surprise exposures."""
    outcomes, states = [], {}
    for run in runs:
        row = []
        for arm in ("regime", "fixed", "adaptive_horizon", "blind"):
            if arm == "blind" and not delay:
                continue
            result, before = play(run, tape, delay, arm)
            if before is not None:
                key = (run.config.seed, arm)
                states[key] = before
                if pre_event is not None:
                    np.testing.assert_array_equal(before, pre_event[key])
            row.append(result[:, REGIME])
            if arm == "regime":
                row.append(result[:, 0])
        outcomes.append(np.column_stack(row))
    return np.stack(outcomes), states


def estimate(sample, indices):
    """All arms reuse each draw, averaging fitted populations before resampling."""
    gaps = sample[..., [0]] - sample[..., 1:]
    data = np.concatenate([sample, gaps], axis=-1)
    return data.mean(axis=(0, 1)), resample(data, indices)


def combine(estimates):
    means, draws = (np.mean(stack, axis=0) for stack in zip(*estimates, strict=True))
    ci = np.quantile(draws, [0.025, 0.975], axis=0).T
    arms = (len(means) + 1) // 2
    names = (*COLUMNS[:arms], *("vs_" + name for name in COLUMNS[1:arms]))
    return {
        name: {"mean": mean, "ci": bounds.tolist()}
        for name, mean, bounds in zip(names, means, ci, strict=True)
    }


def check(row, expected):
    for name, field, j in (
        ("regime", "return", REGIME),
        ("vs_growth", "vs_seat", 0),
        ("vs_fixed", "learned_effect", 0),
    ):
        np.testing.assert_allclose(row[name]["mean"], expected[field][j], atol=1e-10)
        np.testing.assert_allclose(row[name]["ci"], expected[field + "_ci"][j], atol=1e-10)


def sensitivity(runs, report, history=None, log=print):
    cfg = runs[0].config
    paths, seed, draws = report["paths"], report["test_seed"], report["resamples"]
    source, provenance = read_industries(history, steps=cfg.steps) if history else (None, {})
    if history and report["provenance"]["csv_sha256"] != provenance["csv_sha256"]:
        raise ValueError("Supply the archive used in the input study")
    output = {}
    for delay, timing in enumerate(TIMINGS):
        regular, shocks = [], {}
        detail = {}
        for j, scenario in enumerate(SCENARIOS):
            stream = [12, seed, j]
            idx = bootstrap_indices(paths, draws, [13, seed, j])
            pre_event = None
            for event in EVENTS if scenario == "shock" else ("crash",):
                name = event if scenario == "shock" else scenario
                log(f"{timing} · {name}")
                tape = synthetic_tape(stream, cfg.steps, paths, cfg.assets, scenario, event=event)
                sample, states = test_group(runs, tape, delay, pre_event)
                result = estimate(sample, idx)
                detail[name] = combine([result])
                if event == "crash":
                    check(detail[name], report["scenarios"][scenario][timing])
                if scenario == "shock":
                    if pre_event is None:
                        pre_event = states
                    shocks[name] = result
                else:
                    regular.append(result)
        # Identical crash/rally indices make this equivalent to averaging paired paths first.
        shocks["symmetric"] = tuple(
            (a + b) / 2 for a, b in zip(shocks["crash"], shocks["rally"], strict=True)
        )
        mix = {
            event: combine(regular if event == "no_event_paths" else [*regular, shocks[event]])
            for event in MIXES
        }
        check(mix["crash"], report["synthetic"][timing])
        output[timing] = {"mix": mix, "individual": detail}
        if source is not None and delay:
            log("delayed · historical")
            sample, _ = test_group(runs, source, delay)
            idx = bootstrap_indices(provenance["blocks"], draws, [13, seed, len(SCENARIOS)], block=4)
            historical = combine([estimate(sample, idx)])
            check(historical, report["historical"][timing])
            output[timing]["historical"] = historical
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=EXAMPLE)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(1)
    report = json.loads((args.study / "summary.json").read_text())
    runs = [Challenger.load(args.study / f"seed-{seed}.pt") for seed in report["seeds"]]
    results = sensitivity(runs, report, args.history)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
