"""Policy mixing, data separation and independent checks of the released summaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.blend import BLEND, CANDIDATES, DEVELOPMENT, FITS, horizon_weight, mixture
from src.environment.market import SCENARIOS, synthetic_tape
from src.league_benchmark import simulate
from src.refill import METRICS, REFILL, SPEEDS, estimate, load_conditions, summarize
from src.retraining import SEEDS, UPDATES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def population():
    return load_conditions(FITS)[0]


@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize("refill", [0.25, 1.0])
def test_mixture_limits_recover_each_policy(population, delay, refill):
    tape = synthetic_tape(467, 24, 3, 3)
    for weight, name in [("0", "regime"), ("1", "horizon")]:
        expected = simulate(population[name], tape, delay, refill=refill)
        result = simulate(
            population["regime"], tape, delay, refill=refill, mixture=mixture(population, weight)
        )
        for key in expected:
            np.testing.assert_array_equal(result[key], expected[key])


def test_relative_trend_odds_ignore_weak_mass_but_threshold_still_observes_it():
    p = np.array([[0.1, 0.6, 0.3], [0.2, 0.0, 0.8], [0.4, 0.5, 0.1], [0.25, 0.5, 0.25]])
    np.testing.assert_allclose(horizon_weight(p, "direction").ravel(), [0.75, 0.8, 0.2, 0.5])
    np.testing.assert_array_equal(horizon_weight(p, "trend"), p[:, [2]])
    np.testing.assert_allclose(horizon_weight(p, "nonreversal"), 1 - p[:, [0]])
    with pytest.raises(ValueError):
        horizon_weight(p, "junk")


def test_paired_intervals_match_direct_resampling_within_markets():
    rng = np.random.default_rng(4391)
    pairs, draws = [], []
    for _ in SCENARIOS:
        values = rng.uniform(0, 0.1, size=(len(SEEDS), 8, len(BLEND.arms), len(METRICS)))
        indices = rng.integers(0, 8, size=(117, 8))
        pairs.append(estimate(values, indices))

        # Resample complete paths, keeping every fit and policy together.
        sample = values[:, indices, :, :2].mean(axis=(0, 2))
        net = sample[..., 0]
        score = net - 0.2 * sample[..., 1]
        draws.append(np.stack((net, score), axis=-1))

    table = summarize(pairs, BLEND.arms)
    means = np.mean(draws, axis=0)
    for i, key in enumerate(BLEND.arms[1:], start=1):
        ci = np.quantile(means[:, 0] - means[:, i], [0.025, 0.975], axis=0)
        np.testing.assert_allclose(table[key]["gap_ci"], ci[:, 0], atol=1e-14)
        np.testing.assert_allclose(table[key]["score_gap_ci"], ci[:, 1], atol=1e-14)


def test_frozen_choice_and_separate_streams():
    screen = json.loads((EXAMPLES / "blend/development.json").read_text())
    assert screen["seeds"] == list(SEEDS)
    assert screen["paths"] == 128
    assert screen["stream"] == [DEVELOPMENT.namespace, DEVELOPMENT.seed]
    assert len({(d.namespace, d.seed) for d in [BLEND, REFILL, DEVELOPMENT]}) == 3
    results = screen["candidates"]
    assert tuple(results) == CANDIDATES
    for row in results.values():
        assert row["score"] == pytest.approx(row["return"] - 0.2 * row["drawdown"])
    assert max(CANDIDATES[:3], key=lambda k: results[k]["score"]) == "direction"
    assert max(CANDIDATES[3:], key=lambda k: results[k]["score"]) == "0.5"


@pytest.mark.parametrize("folder,design", [("refill", REFILL), ("blend", BLEND)])
def test_release_metrics_pair_before_aggregation(folder, design):
    data = json.loads((EXAMPLES / folder / "summary.json").read_text())
    assert data["test_seed"] == design.seed
    assert data["updates"] == UPDATES and data["seeds"] == list(SEEDS)
    assert data["paths"] == 1024 and data["resamples"] == 2000
    assert data["primary"] == "delayed/slow"
    assert data["refill"] == SPEEDS
    assert set(data["timing"]) == {"immediate", "delayed"}
    for group in data["timing"].values():
        assert set(group) == set(SPEEDS)
        for table in group.values():
            subsets = table["scenarios"]
            assert tuple(subsets) == SCENARIOS
            for scope in [table["overall"], *subsets.values()]:
                assert tuple(scope) == design.arms
                target = scope[design.arms[0]]
                for name, row in scope.items():
                    assert len(row["seed_scores"]) == len(row["seed_returns"]) == 5
                    assert row["score"] == pytest.approx(np.mean(row["seed_scores"]))
                    assert row["return"] == pytest.approx(np.mean(row["seed_returns"]))
                    assert row["score"] == pytest.approx(row["return"] - 0.2 * row["drawdown"])
                    if row is not target:
                        np.testing.assert_allclose(
                            row["seed_gaps"], np.array(target["seed_returns"]) - row["seed_returns"]
                        )
                        for key, field in [("gap", "return"), ("score_gap", "score")]:
                            assert row[key] == pytest.approx(target[field] - row[field])
                            lo, hi = row[key + "_ci"]
                            assert np.isfinite([lo, hi]).all() and lo <= hi
                    if scope is table["overall"]:
                        for metric in ("return", "cost", "cash", "turnover", "drawdown", "score"):
                            expected = np.mean([s[name][metric] for s in subsets.values()])
                            assert row[metric] == pytest.approx(expected)
            assert table["overall"]["hold"]["turnover"] == 0
