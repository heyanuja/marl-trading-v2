import csv
import gzip
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.benchmark import HOLD, RULE, benchmark, check_runs, crash_sensitivity, interval, simulate
from src.environment.market import SCENARIOS, synthetic_tape
from src.environment.trading_env import STANDARD
from src.experiment import SEATS, Experiment, Training


def test_hold_control_has_known_return_no_costs_and_no_competition_effect():
    tape = synthetic_tape(19, 20, 12, 3, "shock")
    run = Experiment(Training(steps=20))
    outcomes = simulate(run.agents, tape, STANDARD)
    separate = simulate(run.agents, tape, replace(STANDARD, shared=False))
    expected = (tape.prices[-1] / tape.prices[0] - 1).sum(-1) / 4
    np.testing.assert_allclose(outcomes["return"][:, HOLD], expected, atol=1e-12)
    np.testing.assert_array_equal(separate["return"][:, HOLD], outcomes["return"][:, HOLD])
    assert not np.array_equal(outcomes["return"][:, 0], separate["return"][:, 0])
    for name in ("cost", "turnover", "unfilled"):
        assert not outcomes[name][:, HOLD].any()


def test_crash_mix_preserves_fixed_scenario_weights():
    gaps = {s: np.full((2, 20), 0.04 if s == "shock" else -0.01) for s in SCENARIOS}
    ci = crash_sensitivity(gaps, 123)
    np.testing.assert_allclose(ci[0], [-0.01, -0.01])
    np.testing.assert_allclose(ci[20], [0, 0], atol=1e-15)
    np.testing.assert_allclose(ci[100], [0.04, 0.04])


def test_control_check_rejects_unmatched_or_duplicate_seeds():
    cfg = Training()
    run = Experiment(cfg)
    with pytest.raises(ValueError):
        check_runs([run, run], None)
    with pytest.raises(ValueError):
        check_runs([run], [run])
    with pytest.raises(ValueError):
        check_runs([run, Experiment(replace(cfg, seed=9, steps=23))], None)


def test_interval_resamples_paths_not_duplicate_training_seeds():
    values = np.array([[[0.1], [0.2]], [[0.3], [0.2]]])
    bootstrap = np.array([[0, 0], [1, 1], [0, 1]])
    np.testing.assert_allclose(interval(values, bootstrap), [[0.2, 0.2]])
    assert interval(values[:, :1], bootstrap) is None


def test_reports_roundtrip_and_pairing(tmp_path):
    cfg = Training(steps=5)
    runs = [Experiment(cfg), Experiment(replace(cfg, seed=123))]
    direct = [Experiment(replace(e.config, ppo=replace(cfg.ppo, prior_scale=0))) for e in runs]
    raw = tmp_path / "test.csv.gz"
    report = benchmark(runs, 4, 34, direct=direct, raw_path=raw)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report == benchmark(runs, 4, 34, direct=direct)
    with gzip.open(raw, "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(SEATS) * len(SCENARIOS) * 2 * 4
    assert report["events"]["crash"]["return"] == report["scenarios"]["shock"]["return"]
    assert all(0 <= w <= 1 for w in report["pre_event_cash"])
    s = report["scenarios"]["rotation"]
    assert s["vs_rule"][RULE] == s["vs_hold"][HOLD] == s["prior_effect"][HOLD] == 0
    for i, name in enumerate(SEATS):
        selected = [r for r in rows if r["scenario"] == "rotation" and r["seat"] == name]
        assert np.mean([float(r["return"]) for r in selected]) == pytest.approx(s["return"][i])


def test_residual_control_starts_at_public_rule_when_adjustment_is_zero():
    run = Experiment(Training())
    model = run.agents[0].model
    with torch.no_grad():
        model.actor[-1].weight.zero_()
    tape = synthetic_tape(32, 6, 4)
    outcome = simulate(run.agents, tape, STANDARD)
    np.testing.assert_allclose(outcome["return"][:, 0], outcome["return"][:, RULE], atol=1e-7)
