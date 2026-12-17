"""Bundle fitted networks, simulated markets and aggregate results into one offline HTML file."""

import argparse
import base64
import json
from pathlib import Path

from src.environment.market import EVENTS, SCENARIOS, synthetic_tape

HERE = Path(__file__).parent
EXAMPLES = HERE.parents[1] / "examples"


def export_actor(agent):
    model = agent.model

    def linear(layer):
        return [layer.weight.detach().tolist(), layer.bias.detach().tolist()]

    return {
        "encode": linear(model.encode[0]),
        "actor": linear(model.actor[0]),
        "out": linear(model.actor[2]),
        "prior": model.prior_scale,
        "priorIndex": int(model.prior_index),
    }


def export_tape(tape, path):
    return {"prices": tape.prices[:, path].tolist(), "depth": tape.depth[:, path].tolist()}


def replay_inputs(config, report, namespace):
    count = min(12, report["paths"])
    tapes, events = {}, {}
    for j, name in enumerate(SCENARIOS):
        stream = [namespace, report["test_seed"], j]
        tape = synthetic_tape(stream, config.steps, count, config.assets, name)
        tapes[name] = [export_tape(tape, i) for i in range(count)]
        if name == "shock":
            events["steps"] = tape.event_steps.tolist()
            for event in EVENTS[1:]:
                arm = synthetic_tape(stream, config.steps, count, config.assets, name, event=event)
                events[event] = arm.prices.swapaxes(0, 1).tolist()
    return {"tapes": tapes, "events": events}


def demo_data(runs, report):
    return {
        **replay_inputs(runs[0].config, report, 1),
        "models": [[export_actor(agent) for agent in run.agents] for run in runs],
        "report": report,
        "training": [[[round(r, 7) for r in row["returns"][:2]] for row in run.history] for run in runs],
    }


def league_data(runs, report):
    return {
        **replay_inputs(runs[0].config, report, 12),
        "actors": [export_actor(run.agent) for run in runs],
        "report": report,
    }


def build_demo(runs, report, output, *, league=None, refill=None):
    data = demo_data(runs, report)
    if league is not None:
        challengers, study = league
        if report["seeds"] != study["seeds"] or study["seeds"] != [r.config.seed for r in challengers]:
            raise ValueError("Both studies must use the same training seeds in the same order")
        if any(len(run.history) != study["updates"] for run in challengers):
            raise ValueError("Checkpoint update count differs from the benchmark")
        data["league"] = league_data(challengers, study)
        if refill is not None:
            horizons, comparison, blend = refill
            if comparison["seeds"] != study["seeds"] or comparison["seeds"] != [
                run.config.seed for run in horizons
            ]:
                raise ValueError("Match the training populations in the two studies")
            if any(
                len(run.history) != comparison["updates"]
                or run.config.horizon != 4
                or not run.config.mixed_refill
                for run in horizons
            ):
                raise ValueError("Unexpected Horizon PPO checkpoint")
            data["league"]["horizons"] = [export_actor(run.agent) for run in horizons]
            data["league"]["refill"] = comparison
            if blend["seeds"] != study["seeds"] or blend["test_seed"] == comparison["test_seed"]:
                raise ValueError("The blend evaluation requires matched models and a separate path stream")
            data["league"]["blend"] = blend
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for filename in (
        "style.css",
        "engine.js",
        "app.js",
        "links.js",
        "experiment.js",
        "social.html",
        "lab.html",
        "lab.js",
        "lab.css",
        "liquidity.html",
        "liquidity.js",
        "liquidity.css",
        "match.js",
        "auction.js",
        "challenge.html",
        "challenge.js",
        "research.html",
        "research.js",
        "league.css",
    ):
        value = ""
        if league is not None or filename in ("style.css", "engine.js", "app.js"):
            value = (HERE / filename).read_text(encoding="utf-8")
        html = html.replace("{{" + filename + "}}", value)
    if league is not None:
        pdf = EXAMPLES.parent / "output/pdf/when-orders-wait.pdf"
        html = html.replace("{{paper}}", base64.b64encode(pdf.read_bytes()).decode("ascii"))
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html = html.replace("{{data}}", encoded.replace("<", r"\u003c"))
    Path(output).write_text(html, encoding="utf-8")


def frozen_study():
    """Shared input for the interactive research page and the printable report."""
    study = json.loads((EXAMPLES / "challenger/summary.json").read_text())
    for name in ("attribution", "sensitivity"):
        study[name] = json.loads((EXAMPLES / "challenger" / f"{name}.json").read_text())
    controls = json.loads((EXAMPLES / "retrained/summary.json").read_text())
    if controls["seeds"] != study["seeds"] or controls["updates"] != study["updates"]:
        raise ValueError("Retrained controls must match the released seeds and training budget")
    study["retraining"] = controls
    return study


def release(output):
    """Recreate the portfolio demo from the frozen studies, including the game and brief."""
    from src.league import Challenger

    baseline = json.loads((EXAMPLES / "study/benchmark.json").read_text())
    study = frozen_study()
    runs = [Challenger.load(EXAMPLES / "challenger" / f"seed-{s}.pt") for s in study["seeds"]]
    comparison = json.loads((EXAMPLES / "refill/summary.json").read_text())
    blend = json.loads((EXAMPLES / "blend/summary.json").read_text())
    horizons = [Challenger.load(EXAMPLES / "refill/horizon" / f"seed-{s}.pt") for s in study["seeds"]]
    build_demo(
        [run.reference for run in runs],
        baseline,
        output,
        league=(runs, study),
        refill=(horizons, comparison, blend),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new HTML file to create")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    release(args.output)
