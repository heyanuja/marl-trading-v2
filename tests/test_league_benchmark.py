import csv
import gzip
import json

import numpy as np
import pytest

from src.environment.market import SCENARIOS, synthetic_tape
from src.league import REGIME, Challenger, LeagueConfig
from src.league_benchmark import benchmark, bootstrap_indices, resample, simulate


def test_bootstrap_keeps_temporal_neighbors_and_seeds_together():
    idx = bootstrap_indices(13, 200, [5, 3], block=4)
    assert idx.shape == (200, 13)
    for j in (0, 4, 8):
        np.testing.assert_array_equal(np.diff(idx[:, j : j + 4], axis=1) % 13, 1)
    assert ((idx[:, 0] == 12) & (idx[:, 1] == 0)).any()
    x = np.arange(13.0)[:, None]
    # Paired path values exactly cancel even though between-seed variance is large.
    np.testing.assert_array_equal(resample(np.stack([x, -x]), idx), 0)


def test_passive_value_and_crossed_volume():
    run = Challenger(LeagueConfig(7))
    tape = synthetic_tape(7, 12, 4, 5)
    data = simulate(run, tape, 1)
    expected = ((tape.prices[-1] / tape.prices[0]).sum(axis=-1) + 1) / 6 - 1
    np.testing.assert_allclose(data["return"][:, 5], expected)
    assert (data["matched"] <= data["traded"] + 1e-8).all()
    assert data["matched"].sum() > 0
    assert not data["cost"][:, 5].any()


def test_paired_arms_resampling_and_trial_export(tmp_path):
    runs = [Challenger(LeagueConfig(seed=s, steps=4)) for s in (7, 19)]
    trials = tmp_path / "synthetic.csv.gz"
    report = benchmark(runs, paths=3, seed=84, raw_path=trials, draws=40)
    json.dumps(report, allow_nan=False)
    assert "historical" not in report
    groups = report["synthetic"]
    a, b = groups["immediate"], groups["delayed"]
    np.testing.assert_allclose(np.subtract(b["return"], a["return"]), b["delay_effect"], atol=1e-12)
    assert b["vs_seat"][REGIME] == 0
    assert b["learned_effect"][0] == pytest.approx(b["return"][REGIME] - b["rule_return"][0])
    assert b["cost_saving"][5] == b["auction_effect"][5] == 0
    assert b["cross_share"][5] == 0
    means = [s["immediate"]["return"] for s in report["scenarios"].values()]
    np.testing.assert_allclose(np.mean(means, axis=0), a["return"])
    with gzip.open(trials, "rt") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * 2 * len(SCENARIOS) * 3
    assert {row["scenario"] for row in rows} == set(SCENARIOS)
    assert {row["timing"] for row in rows} == {"immediate", "delayed"}
    with pytest.raises(ValueError, match="distinct"):
        benchmark([runs[0]] * 2, paths=1)
