"""Matched training streams, input masks, saved treatment, and paired estimates."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents.regime import order_filter
from src.environment.market import synthetic_tape
from src.experiment import Experiment, Training
from src.league import REGIME, Challenger, Match, rolling_forecast
from src.league_benchmark import simulate
from src.retraining import (
    ARMS,
    CONTROLS,
    METRICS,
    SEEDS,
    UPDATES,
    combine,
    configuration,
    estimate,
    load_runs,
    study,
)


def test_signals_affect_features_and_gate_but_keep_the_real_queue():
    tape = synthetic_tape(307, 12, 4, 3)
    agents = Experiment(Training()).agents
    books = {key: Match(tape, signal=key, delay=1) for key in ("regime", "blind", "rolling")}
    order = np.full((4, 3), 0.71)
    for book in books.values():
        _, info = book.advance(agents, order)
        assert not info["notional"].any()
    for _ in range(3):
        for book in books.values():
            book.advance(agents, order)
    regular, blind, rolling = [b.inputs() for b in books.values()]
    assert np.all(regular[..., -3] == 1)
    assert np.all(rolling[..., -3] == 1)
    assert np.all(blind[..., -3:-1] == 0)
    assert np.all(regular[..., -2] > 0)
    np.testing.assert_allclose(blind[..., -1], books["blind"].filter.forecast, atol=1e-7)
    np.testing.assert_allclose(rolling[..., -1], rolling_forecast(books["rolling"].obs[:, REGIME], 1))
    assert (rolling[..., -6:-3] == [0.25, 0.5, 0.25]).all()
    np.testing.assert_allclose(rolling[..., -2], order_filter(order, 0.5, 4))
    assert not np.allclose(regular[..., -1], rolling[..., -1])
    with pytest.raises(ValueError, match="signal"):
        Match(tape, signal="unknown")


@pytest.mark.parametrize("arm", CONTROLS)
def test_control_pairing_and_checkpoint(arm, tmp_path):
    def model(variant):
        return Challenger(replace(configuration(variant, 7), markets=3, steps=8))

    full, control = model("regime"), model(arm)
    for a, b in zip(full.agent.model.parameters(), control.agent.model.parameters(), strict=True):
        assert torch.equal(a, b)
    for _ in range(2):
        first, other = full.training_match(), control.training_match()
        assert first.delay == other.delay
        assert first.book.config == other.book.config
        np.testing.assert_array_equal(first.book.tape.prices, other.book.tape.prices)
        np.testing.assert_array_equal(first.book.tape.depth, other.book.tape.depth)
        full.train_step()
        control.train_step()
    file = tmp_path / "control.pt"
    control.save(file)
    restored = Challenger.load(file)
    assert restored.config == control.config
    assert restored.train_step() == control.train_step()
    for k, v in simulate(restored, first.book.tape, 1).items():
        assert np.isfinite(v).all(), k


def test_opposite_seed_gaps_cancel_before_resampling():
    data = np.zeros((2, 3, len(ARMS), len(METRICS)))
    data[0, :, 0, 0] = [0.1, 0.2, 0.3]
    data[1, :, 0, 0] = -data[0, :, 0, 0]
    rows = combine([estimate(data, np.array([[0, 0, 0], [1, 2, 2]]))])
    assert rows["rolling"]["gap_ci"] == [0.0, 0.0]
    np.testing.assert_allclose(rows["rolling"]["seed_gaps"], [0.2, -0.2])


def test_balanced_mix_weights_paired_jumps_once():
    runs = {
        key: Challenger(replace(configuration(key, 7), markets=3, steps=8)) for key in ("regime", *CONTROLS)
    }
    out = study([runs], paths=4, draws=16, log=lambda _: None)
    json.dumps(out, allow_nan=False)
    for timing in ("immediate", "delayed"):
        table = out[timing]
        rows = table["scenarios"]
        for key in ARMS:
            jump = rows["rally"][key]["return"] - rows["shock"][key]["return"]
            a, b = table["crash"][key], table["balanced"][key]
            assert b["return"] == pytest.approx(a["return"] + 0.1 * jump)
            if key != "regime":
                assert b["gap"] == pytest.approx(table["balanced"]["regime"]["return"] - b["return"])


def test_released_controls_have_matching_histories_and_paired_results():
    root = Path(__file__).resolve().parents[1] / "examples/retrained"
    populations = load_runs(root)
    report = json.loads((root / "summary.json").read_text())
    assert report["seeds"] == list(SEEDS)
    assert report["updates"] == UPDATES
    for group in populations:
        assert len(group["regime"].history) == UPDATES
        for k in CONTROLS:
            assert any(
                not torch.equal(left, right)
                for left, right in zip(
                    group["regime"].agent.model.actor.parameters(),
                    group[k].agent.model.actor.parameters(),
                    strict=True,
                )
            )
    for timing in ("immediate", "delayed"):
        table = report[timing]
        for case in [table["balanced"], table["crash"], *table["scenarios"].values()]:
            assert set(case) == set(ARMS)
            for name, data in case.items():
                assert data["return"] == pytest.approx(np.mean(data["seed_returns"]))
                if name == "regime":
                    continue
                differences = np.subtract(case["regime"]["seed_returns"], data["seed_returns"])
                np.testing.assert_allclose(differences, data["seed_gaps"], atol=1e-12)
                assert np.mean(differences) == pytest.approx(data["gap"])
                assert data["gap_ci"][0] <= data["gap_ci"][1]
