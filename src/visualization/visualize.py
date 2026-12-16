"""Bundle fitted networks, held-out tapes and benchmark results in one offline HTML file."""

import json
from pathlib import Path

from src.environment.market import EVENTS, SCENARIOS, synthetic_tape

HERE = Path(__file__).parent


def export_actor(agent):
    model = agent.model

    def linear(layer):
        return [layer.weight.detach().tolist(), layer.bias.detach().tolist()]

    return {
        "encode": linear(model.encode[0]),
        "actor": linear(model.actor[0]),
        "out": linear(model.actor[2]),
        "prior": model.prior_scale,
    }


def export_tape(tape, path):
    return {"prices": tape.prices[:, path].tolist(), "depth": tape.depth[:, path].tolist()}


def demo_data(runs, report):
    config = runs[0].config
    count = min(12, report["paths"])
    tapes, events = {}, {}
    for j, name in enumerate(SCENARIOS):
        tape = synthetic_tape([1, report["test_seed"], j], config.steps, count, config.assets, name)
        tapes[name] = [export_tape(tape, i) for i in range(count)]
        if name == "shock":
            events["steps"] = tape.event_steps.tolist()
            for event in EVENTS[1:]:
                arm = synthetic_tape(
                    [1, report["test_seed"], j], config.steps, count, config.assets, name, event=event
                )
                events[event] = arm.prices.swapaxes(0, 1).tolist()
    return {
        "models": [[export_actor(agent) for agent in run.agents] for run in runs],
        "tapes": tapes,
        "events": events,
        "report": report,
        "training": [[[round(r, 7) for r in row["returns"][:2]] for row in run.history] for run in runs],
    }


def build_demo(runs, report, output):
    data = json.dumps(demo_data(runs, report), separators=(",", ":"), allow_nan=False)
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for filename in ("style.css", "engine.js", "app.js"):
        html = html.replace("{{" + filename + "}}", (HERE / filename).read_text(encoding="utf-8"))
    html = html.replace("{{data}}", data.replace("<", r"\u003c"))
    Path(output).write_text(html, encoding="utf-8")
