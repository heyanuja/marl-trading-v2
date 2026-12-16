import json
from pathlib import Path

import numpy as np

from src.environment.market import synthetic_tape
from src.environment.trading_env import Feature
from src.league import REGIME, Challenger, LeagueConfig
from src.sensitivity import adjusted_rule, check, play


def test_adaptive_rule_corrects_direction_when_delay_changes_horizon():
    local = np.zeros((1, 2, len(Feature)), dtype=np.float32)
    local[..., Feature.RETURN] = [1, 0]
    local[..., Feature.FORECAST] = [-0.5, 0]
    np.testing.assert_allclose(adjusted_rule(local, 0), np.tanh([[-1, 0]]))
    np.testing.assert_allclose(adjusted_rule(local, 1), np.tanh([[0.5, 0]]))


def test_simple_arm_matches_original_if_execution_is_immediate():
    run = Challenger(LeagueConfig(7))
    tape = synthetic_tape(81, 32, 7, 3, "shock")
    values, _ = play(run, tape, 0, "adaptive_horizon")
    np.testing.assert_allclose(values[:, REGIME], values[:, 4], atol=1e-12)
    blind, positions = play(run, tape, 1, "blind")
    rally = synthetic_tape(81, 32, 7, 3, "shock", event="rally")
    changed, comparison = play(run, rally, 1, "blind")
    np.testing.assert_array_equal(positions, comparison)
    assert not np.array_equal(blind, changed)


def test_sensitivity_reproduces_original_and_pairs_jump_arms():
    folder = Path(__file__).resolve().parents[1] / "examples/challenger"
    frozen = json.loads((folder / "summary.json").read_text())
    followup = json.loads((folder / "sensitivity.json").read_text())
    for timing, table in followup.items():
        mixes = table["mix"]
        check(mixes["crash"], frozen["synthetic"][timing])
        assert ("vs_blind" in mixes["crash"]) == (timing == "delayed")
        for key, data in mixes["symmetric"].items():
            arms = [mixes[name][key]["mean"] for name in ("crash", "rally")]
            np.testing.assert_allclose(np.mean(arms), data["mean"], atol=1e-12)
    check(followup["delayed"]["historical"], frozen["historical"]["delayed"])
