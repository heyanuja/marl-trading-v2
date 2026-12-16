# MARL Trading v2

**What does reinforcement learning add to a trading rule when six traders compete for liquidity?**

Two PPO agents and four fixed strategies trade three synthetic assets. Each decision changes the prices traders pay and the quantity they can fill. The underlying price path stays fixed, so the same surprise can be replayed as a crash, a rally, or no jump at all.

**[Open the interactive demo](demo.html)** · [Read the study](docs/study.md) · [Inspect the results](examples/study/benchmark.json) · [Run the notebook](notebooks/analysis.ipynb)

[![An interactive market replay with portfolio paths, six ranked traders, trade history and asset allocation](docs/market-replay.png)](demo.html)

## Try it in a minute

Open **`demo.html`** in any modern browser. On GitHub, download the raw HTML file first. It contains all five pairs of trained actors, the replay inputs and the benchmark summary. Everything runs offline.

1. Choose **Flash crash**. Switch among **Crash**, **No jump** and **Rally**. Only the jump term changes. Watch the relative ranking of Growth PPO and the adaptive rule.
2. Select a trader, drag the timeline, then click a fill in **Trade log**. See how the model changed the rule’s order, how much cleared, and where the costs went.
3. In **Settings**, reduce depth or give every strategy its own book. The dotted line keeps the original outcome in view.
4. Under **Benchmarks**, move **Crash share** from 20% to 0%. The apparent advantage almost vanishes.

## What happened

Five training seeds, 1,024 fresh paths per scenario and 96 steps per episode. Each cell is the mean change in account value after costs. The final row weights the five scenarios equally.

| Scenario | Growth PPO | Defensive PPO | Adaptive rule | Buy & hold |
| --- | ---: | ---: | ---: | ---: |
| Regime shifts | +3.91% | +2.51% | +4.04% | +0.41% |
| Trending | +10.41% | +7.57% | +9.52% | +0.38% |
| Mean reversion | +3.16% | +1.63% | +3.71% | +0.05% |
| Flash crash | +0.39% | +0.98% | −2.99% | −7.46% |
| Pure noise | −0.67% | −0.37% | −0.51% | +0.03% |
| **Equal mix** | **+3.44%** | **+2.46%** | **+2.76%** | **−1.32%** |

Growth PPO’s lead over the adaptive rule was **0.68 percentage points** in the equal mix and **0.01 points** without crash paths. Just before the surprise, Growth PPO held 69.5% cash on average, compared with 36.3% for the rule. Replacing the crash with an equally sized upward log-price jump put Growth PPO **4.18 points behind**. The experiment supports an exposure-based explanation.

These are simulated episode returns. The generator deliberately includes predictable price dynamics. The results provide no evidence of profitability on real assets.

## Run locally

The demo needs no Python environment. For training and evaluation, the reference run used Python 3.11 on CPU.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

This trains both policies and writes a new directory under `runs/` containing checkpoints, `benchmark.json`, path-level `trials.csv.gz` and a standalone `demo.html`. An existing output directory is never overwritten.

| Goal | Command |
| --- | --- |
| Quick end-to-end check | `python train.py --updates 2 --paths 8` |
| Reproduce the study from the included checkpoints | `python train.py --from-run examples/study --updates 0 --paths 1024 --test-seed 14057` |
| Train the full study from scratch | `python train.py --seeds 7 19 43 71 101 --updates 400 --control --paths 1024 --test-seed 14057` |
| Continue the supplied models and controls | `python train.py --from-run examples/study --updates 20` |
| Save models without evaluation | `python train.py --train-only --updates 400` |

Use `--out PATH` for a named run. `--updates` always counts additional updates. `--from-run` restores the actors, critics, optimizer states, update history and random state. `--control` trains a second population from the same seeds without adding the rule to the action mean.

## Project map

- [Market generator](src/environment/market.py) and [auction](src/environment/trading_env.py) handle correlated paths, shared depth, long-only inventory, costs and portfolio accounting.
- [Agents](src/agents) and [training loop](src/experiment.py) implement separate PPO policies with centralized critics. The deployed actors use only local and public features.
- [Evaluation](src/benchmark.py) pairs paths, isolates liquidity competition, changes the sign of the jump and estimates uncertainty.
- [Browser source](src/visualization) includes a small inference engine and the HTML builder. Every training run produces a fresh demo.
- [Study notes](docs/study.md) cover the market equations, controls, metrics, limitations and v1 audit. [Original v1 figures](results) remain available for historical comparison.

## Verify the implementation

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check src tests train.py
ruff format --check src tests train.py
```

Node enables the numerical browser parity tests. With Playwright and Chrome available, `node tests/browser.cjs` also checks the offline UI, playback, scenario changes, mobile widths and CSV downloads. Optional notebook dependencies are in `requirements-notebook.txt`.
