"""Run the real trained browser actors against the Python auction, step by step."""

import json
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.environment.market import Tape, synthetic_tape
from src.environment.trading_env import STANDARD
from src.league import Challenger, Match
from src.visualization.visualize import export_actor, export_tape

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
JS = """
const engine = require('./src/visualization/engine.js');
const {tape, models, config, options} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(engine.simulate(tape, models, config, options)));
"""


@pytest.mark.skipif(NODE is None, reason="Node.js required for engine comparison")
@pytest.mark.parametrize(
    "assets,delay,crossing,guest,rule",
    [
        (3, 0, True, False, False),
        (5, 1, True, False, False),
        (3, 0, True, True, False),
        (3, 1, True, True, True),
        (2, 1, False, False, False),
    ],
)
def test_challenger_browser_parity(assets, delay, crossing, guest, rule):
    run = Challenger.load(ROOT / "examples/challenger/seed-7.pt")
    start = 32 if guest else 0
    steps = 24 if guest else 96
    path = synthetic_tape(501, steps + start, 1, assets, "shock")
    tape = Tape(path.prices[start:], path.depth[start:])
    warmup = path.prices[:start]
    config = replace(STANDARD, depth=0.15, fee_bps=4)
    orders = np.random.default_rng(47).uniform(-1, 1, size=(steps, 1, assets))
    params = {
        "models": [export_actor(a) for a in run.reference.agents],
        "tape": export_tape(tape, 0),
        "config": asdict(config),
        "options": {
            "challenger": export_actor(run.agent),
            "delay": delay,
            "crossing": crossing,
            "guest": guest,
            "rule": rule,
            "warmup": warmup[:, 0].tolist(),
            "orders": orders[:, 0].tolist() if guest else None,
        },
    }
    out = subprocess.run(
        [NODE, "-e", JS],
        input=json.dumps(params),
        text=True,
        check=True,
        cwd=ROOT,
        capture_output=True,
        timeout=15,
    )
    frames = json.loads(out.stdout)
    match = Match(tape, config, delay=delay, crossing=crossing, guest=guest, warmup=warmup)
    assert len(frames) == steps + 1
    np.testing.assert_allclose(frames[0]["beliefs"], match.filter.probabilities[0])
    for t, frame in enumerate(frames[1:]):
        local = match.inputs()
        if rule:
            cmd = np.tanh(local[..., -1] * run.config.ppo.prior_scale)
        else:
            cmd = run.agent.act(torch.from_numpy(local)).numpy()
        _, info = match.advance(run.reference.agents, cmd, orders[t] if guest else None)
        np.testing.assert_allclose(frame["beliefs"], match.filter.probabilities[0], atol=1e-10)
        accounts = frame["accounts"]
        for key, expected in (
            ("cash", match.book.cash),
            ("nav", match.book.wealth),
            ("units", match.book.units),
        ):
            np.testing.assert_allclose([a[key] for a in accounts], expected[0], atol=0.025, rtol=1e-6)
        for key, target in (("amount", "notional"), ("requested", "requested"), ("crossed", "crossed")):
            actual = [[trade[key] for trade in a["trades"]] for a in accounts]
            np.testing.assert_allclose(actual, info[target][0], atol=0.025, rtol=1e-6)
        costs = [sum(trade["cost"] for trade in a["trades"]) for a in accounts]
        np.testing.assert_allclose(costs, info["cost"][0], atol=0.0001)


@pytest.mark.skipif(NODE is None, reason="Node.js required for engine comparison")
@pytest.mark.parametrize(
    "seed,delay,crossing,rule,refill",
    [
        (7, 1, True, False, 0.25),
        (19, 0, False, False, 0.25),
        (43, 1, False, True, 0.25),
        (71, 0, True, True, 1.0),
        (101, 1, True, False, 1.0),
    ],
)
def test_four_move_policy_and_depth_recovery(seed, delay, crossing, rule, refill):
    run = Challenger.load(ROOT / f"examples/refill/horizon/seed-{seed}.pt")
    tape = synthetic_tape([17, 88, seed], 96, 1, 3, "shock")
    cfg = replace(STANDARD, depth=0.12, fee_bps=7)
    params = {
        "models": [export_actor(a) for a in run.reference.agents],
        "tape": export_tape(tape, 0),
        "config": asdict(cfg),
        "options": {
            "challenger": export_actor(run.agent),
            "delay": delay,
            "crossing": crossing,
            "rule": rule,
            "horizon": True,
            "refill": refill,
        },
    }
    out = subprocess.run(
        [NODE, "-e", JS],
        input=json.dumps(params),
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
        timeout=15,
    )
    frames = json.loads(out.stdout)
    match = Match(tape, cfg, delay=delay, crossing=crossing, refill=refill, horizon=4)
    for frame in frames[1:]:
        np.testing.assert_allclose(frame["available"], match.book.available[0, 0], atol=2e-5)
        np.testing.assert_allclose(frame["capacity"], match.book.depth[0, 0], atol=0.03)
        local = match.inputs()
        cmd = (
            np.tanh(local[..., -1] * run.config.ppo.prior_scale)
            if rule
            else run.agent.act(torch.from_numpy(local)).numpy()
        )
        _, info = match.advance(run.reference.agents, cmd)
        accounts = frame["accounts"]
        np.testing.assert_allclose([a["nav"] for a in accounts], match.book.wealth[0], atol=0.03)
        fills = [[trade["amount"] for trade in a["trades"]] for a in accounts]
        np.testing.assert_allclose(fills, info["notional"][0], atol=0.03)


@pytest.mark.skipif(NODE is None, reason="Node.js required for engine comparison")
@pytest.mark.parametrize("method,mix", [("direction", "adaptive"), ("0.5", "equal")])
@pytest.mark.parametrize("delay,refill", [(0, 1.0), (1, 0.25)])
def test_blend_parity_and_visible_weights(method, mix, delay, refill):
    from src.blend import FITS, horizon_weight, mixture
    from src.refill import load_conditions

    fits = load_conditions(FITS)[delay + 1]
    run = fits["regime"]
    tape = synthetic_tape(343, 96, 1, 3, "rotation")
    params = {
        "models": [export_actor(a) for a in run.reference.agents],
        "tape": export_tape(tape, 0),
        "config": asdict(STANDARD),
        "options": {
            "challenger": export_actor(run.agent),
            "partner": export_actor(fits["horizon"].agent),
            "mix": mix,
            "delay": delay,
            "refill": refill,
        },
    }
    out = subprocess.run(
        [NODE, "-e", JS],
        input=json.dumps(params),
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
        timeout=15,
    )
    frames = json.loads(out.stdout)
    sim = Match(tape, delay=delay, refill=refill)
    combined = mixture(fits, method)
    for t, frame in enumerate(frames[1:]):
        local = sim.inputs()
        four = sim.filter.cumulative_forecast(delay, 4, 96 - t)
        weights = sim.filter.probabilities
        command = combined(local, four, weights)
        if t + delay < 96:
            visible = frames[t + 1 + delay]["mixture"]
            np.testing.assert_allclose(visible["weight"], horizon_weight(weights, method), atol=1e-10)
            w = visible["weight"]
            weighted = (1 - w) * np.array(visible["short"]) + w * np.array(visible["long"])
            np.testing.assert_allclose(weighted, command[0], atol=2e-5)
        _, info = sim.advance(run.reference.agents, command)
        np.testing.assert_allclose(
            frame["capacity"],
            sim.book.tape.depth[t, 0] * STANDARD.depth * STANDARD.initial_wealth * frame["available"],
            atol=1e-8,
        )
        np.testing.assert_allclose([a["nav"] for a in frame["accounts"]], sim.book.wealth[0], atol=0.03)
        amounts = [[f["amount"] for f in a["trades"]] for a in frame["accounts"]]
        np.testing.assert_allclose(amounts, info["notional"][0], atol=0.03)
