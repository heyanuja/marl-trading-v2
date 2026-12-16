import json
from pathlib import Path

import numpy as np
import pytest

from src.attribution import components, paired, split, verify
from src.environment.market import SCENARIOS, synthetic_tape
from src.league import Challenger, LeagueConfig
from src.league_benchmark import TIMINGS, simulate


def test_exact_pnl_from_settled_positions_and_costs():
    tape = synthetic_tape(18, steps=18, markets=6, assets=5, scenario="shock")
    run = Challenger(LeagueConfig(7))
    for delay in (0, 1):
        parts, _ = components(run, tape, delay)
        stats = simulate(run, tape, delay)
        np.testing.assert_allclose(parts[..., -1], stats["return"])
        np.testing.assert_allclose(parts[..., -2], -stats["cost"])
        result = split(paired([run], tape, delay).mean(axis=(0, 1)))
        np.testing.assert_allclose(result[:, :-1].sum(-1), result[:, -1])
        np.testing.assert_allclose(result[0, -1], np.mean(stats["return"][:, -1] - stats["return"][:, 5]))


def test_attribution_intervals_match_frozen_paired_gaps():
    folder = Path(__file__).resolve().parents[1] / "examples/challenger"
    study = json.loads((folder / "summary.json").read_text())
    attribution = json.loads((folder / "attribution.json").read_text())
    for name in ("historical", "synthetic", *SCENARIOS):
        data, frozen = (
            item["scenarios"][name] if name in SCENARIOS else item[name] for item in (attribution, study)
        )
        verify(data, frozen)
        for timing in TIMINGS:
            row = frozen[timing]
            for key, interval in (
                ("growth", row["vs_seat_ci"][0]),
                ("hold", row["vs_seat_ci"][5]),
                ("fixed", row["learned_effect_ci"][0]),
            ):
                parts = data[timing][key]
                assert sum(parts["mean"][:-1]) == pytest.approx(parts["mean"][-1])
                np.testing.assert_allclose(parts["ci"][-1], interval, atol=1e-12)
