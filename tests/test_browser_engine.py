"""Check that the offline demo really runs the same experiment."""

import json
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from src.environment.market import synthetic_tape
from src.environment.trading_env import STANDARD, MarketBatch
from src.experiment import SEATS, Experiment, Training, decide
from src.league import Challenger
from src.visualization.visualize import export_actor, export_tape, release

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
JS = """
const engine = require('./src/visualization/engine.js');
const {models, tape, config} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(engine.simulate(tape, models, config)));
"""


def compare_engines(run, tape, config):
    data = {
        "models": [export_actor(agent) for agent in run.agents],
        "tape": export_tape(tape, 0),
        "config": asdict(config),
    }
    raw = subprocess.run(
        [NODE, "-e", JS],
        cwd=ROOT,
        check=True,
        input=json.dumps(data),
        text=True,
        capture_output=True,
        timeout=15,
    )
    replay = json.loads(raw.stdout)
    market = MarketBatch(tape, len(SEATS), config)
    obs = market.observe()
    assert len(replay) == tape.steps + 1
    for frame in replay[1:]:
        actions = decide(run.agents, obs)
        obs, _, _, info = market.step(actions)
        seats = frame["accounts"]
        assert market.t == frame["t"]
        for key, expected in (("cash", market.cash), ("nav", market.wealth)):
            np.testing.assert_allclose([x[key] for x in seats], expected[0], atol=0.02)
        fills = [[trade["amount"] for trade in x["trades"]] for x in seats]
        np.testing.assert_allclose(fills, info["notional"][0], atol=0.02)
        targets = [[trade["action"] for trade in x["trades"]] for x in seats]
        np.testing.assert_allclose(targets, actions[0], atol=0.00002)


@pytest.mark.skipif(NODE is None, reason="Node.js required for JS/Python parity")
@pytest.mark.parametrize("shared,assets,scenario", [(True, 3, "shock"), (False, 2, "rotation")])
def test_browser_matches_native_execution(shared, assets, scenario):
    run = Experiment(Training(steps=12, markets=2, assets=assets))
    run.train_step()
    tape = synthetic_tape(82, 96, 1, assets, scenario)
    compare_engines(run, tape, replace(STANDARD, shared=shared, depth=0.12, fee_bps=9))


def test_portable_demo_matches_sources_and_saved_experiment(tmp_path):
    """Catch a stale HTML bundle, even without a browser installed."""
    folder = ROOT / "examples" / "study"
    html = (ROOT / "demo.html").read_text(encoding="utf-8")
    generated = tmp_path / "index.html"
    release(generated)
    # NumPy exp can differ by a few ulps between architectures. Check exact source,
    # trained weights and reports, allowing roundoff only in generated price paths.
    marker = '<script type="application/json" id="bundle">'

    def unpack(doc):
        prefix, rest = doc.split(marker)
        raw, suffix = rest.split("</script>", 1)
        obj = json.loads(raw)
        prices = []
        for study in (obj, obj["league"]):
            for name in sorted(study["tapes"]):
                for tape in study["tapes"][name]:
                    prices.append(tape.pop("prices"))
            for arm in ("neutral", "rally"):
                prices.extend(study["events"].pop(arm))
        return (prefix, suffix, obj), np.array(prices)

    expected, reference = unpack(html)
    rebuilt, prices = unpack(generated.read_text(encoding="utf-8"))
    assert rebuilt == expected
    np.testing.assert_allclose(prices, reference, rtol=1e-12)
    for filename in (
        "style.css",
        "app.js",
        "engine.js",
        "match.js",
        "challenge.js",
        "auction.js",
        "research.js",
        "experiment.js",
        "links.js",
        "social.html",
        "lab.css",
        "lab.html",
        "lab.js",
        "liquidity.html",
        "liquidity.css",
        "liquidity.js",
    ):
        assert (ROOT / "src" / "visualization" / filename).read_text(encoding="utf-8") in html
    assert "{{" not in html
    bundle = json.loads(html.split(marker)[1].split("</script>")[0])
    report = json.loads((folder / "benchmark.json").read_text())
    assert bundle["report"] == report
    league = bundle["league"]
    source = folder.parent / "challenger"
    frozen = json.loads((source / "summary.json").read_text())
    for analysis in ("attribution", "sensitivity"):
        frozen[analysis] = json.loads((source / f"{analysis}.json").read_text())
    frozen["retraining"] = json.loads((source.parent / "retrained/summary.json").read_text())
    assert league["report"] == frozen
    for name in ("refill", "blend"):
        assert league[name] == json.loads((source.parent / name / "summary.json").read_text())
    for seed, actor in zip(report["seeds"], league["horizons"], strict=True):
        horizon = Challenger.load(source.parent / "refill/horizon" / f"seed-{seed}.pt")
        assert actor == export_actor(horizon.agent)
    assert set(league["tapes"]) == set(frozen["scenarios"])
    for j, (scenario, paths) in enumerate(league["tapes"].items()):
        tape = synthetic_tape([12, frozen["test_seed"], j], 96, len(paths), 3, scenario)
        for k, path in enumerate(paths):
            np.testing.assert_allclose(path["prices"], tape.prices[:, k], rtol=1e-12)
            np.testing.assert_allclose(path["depth"], tape.depth[:, k], rtol=1e-12)
    for seed, actors in zip(report["seeds"], bundle["models"], strict=True):
        fit = Experiment.load(folder / f"seed-{seed}.pt")
        assert len(fit.history) == report["updates"]
        assert actors == [export_actor(agent) for agent in fit.agents]
    for j, (scenario, paths) in enumerate(bundle["tapes"].items()):
        cfg = report["config"]
        tape = synthetic_tape([1, report["test_seed"], j], cfg["steps"], len(paths), cfg["assets"], scenario)
        for k, path in enumerate(paths):
            np.testing.assert_allclose(path["prices"], tape.prices[:, k], rtol=1e-12)
            np.testing.assert_allclose(path["depth"], tape.depth[:, k], rtol=1e-12)
