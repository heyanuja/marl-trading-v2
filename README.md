# MARL Trading · v2.1

**Can a trading agent still use a price signal when its order has to wait?**

Seven traders compete for liquidity in a simulated market. Play against them, follow an order from proposal to fill, or examine how the same policy behaves on historical industry returns.

**[Open the offline demo](demo.html)** · [Watch the 39-second tour](docs/walkthrough.mp4) · [Research brief](output/pdf/when-orders-wait.pdf) · [Study and limitations](docs/transfer.md) · [Executed notebook](notebooks/transfer.ipynb)

[![Trading challenge at round twelve, with the price history, order choices, fills and eight ranked accounts.](docs/trading-challenge.png)](demo.html#challenge)

## Try it in a minute

Download the **raw** [demo.html](demo.html) file and open it in a browser. The trained policies, market simulator, aggregate results and downloadable research brief are bundled inside. No server, accounts or network connection required.

1. **Challenge** · Enter market code `ACDC1000` to try the market pictured above. Sell 5% in A, buy 10% in B and advance. Choose **Hold to the end** for a quick finish. Under **Replay your decisions**, see how much a one-round wait would have changed your balance and rank.
2. **Replay** · Pick **Mean reversion** and switch to **1-step delay**. Click a trader or a fill. Try **Order flow** to see which orders crossed directly, then turn off matching in **Settings** and rerun the same prices.
3. **Research** · Compare simulated and historical returns. Change **Downward jumps only** to **Equal crashes and rallies** in the follow-up experiment. The learned adjustment changes from helping to hurting.

The challenge uses 24 rounds, 32 prior price moves and a separate random generator. Its market code fixes prices and liquidity. Your actions change everyone's fills. The research uses 96-step episodes and separate evaluation paths.

## What the research found

Regime PPO estimates whether recent moves will persist or reverse, adjusts its forecast to the execution delay, then learns a correction with proximal policy optimization. The older Growth PPO trained with immediate execution. Both face the same auction in this comparison.

| Market | Regime PPO | Growth PPO | Buy & hold | Regime minus Growth, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Synthetic, immediate | +3.46% | +3.32% | −1.21% | +0.14 pp [+0.09, +0.19] |
| Synthetic, delayed | +1.36% | −0.60% | −1.21% | **+1.96 pp [+1.86, +2.05]** |
| Historical, immediate | +0.50% | +1.25% | +3.86% | −0.75 pp [−1.06, −0.45] |
| Historical, delayed | +0.40% | +0.42% | +3.86% | **−0.02 pp [−0.39, +0.37]** |

Each return is the mean change in account value after costs over one episode. The five trained populations share 5,120 held-out simulated paths and 173 disjoint historical windows. Intervals resample paths or blocks of windows, conditional on those five fits. All fills are simulated. These are unannualized experiments with no live trading.

**Can a simpler policy catch up?** We trained [15 matched rivals](docs/retraining-protocol.md) and tested a second set of 5,120 synthetic paths with both crash and rally shocks. With delayed execution, explicit timing information helped by 1.45 points over a rival trained without it. A fixed filtered rule beat Regime PPO by 0.61 points but had a 7.14% average maximum drawdown versus 2.63% for Regime PPO.

**Where did the lead go?** The largest synthetic gain came in reversals. The fixed forecast alone also did well there. On [historical industry returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_5_ind_port.html), the delayed challenger held 83.8% cash on average. It had smaller drawdowns than buy-and-hold but missed much of the market’s rise. The [study](docs/transfer.md) breaks the return gap into exposure, timing, asset selection and trading costs.

[![Order flow through the matching auction. Opposing orders trade at mid and the unmatched amount goes to the outside market.](docs/order-flow.png)](demo.html#replay)

## Reproduce the results

Python 3.11, CPU, from the project root. The included weights let you evaluate before training anything.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python challenger.py --paths 8
```

The quick check above runs all five seeds on eight paths per scenario. Use a fresh output directory for every run. Without `--out`, the training scripts create a timestamped directory under `runs/`.

| Goal | Command |
| --- | --- |
| Evaluate the seven traders on all synthetic paths | `python challenger.py --trials --out runs/synthetic` |
| Evaluate the 15 fitted controls | `python -m src.retraining --from-run examples/retrained --out runs/controls` |
| Refit the three control policies on all five seeds | `python -m src.retraining --jobs 2 --out runs/controls-refit` |
| Reproduce the development sweep | `python -m src.selection runs/selection.csv` |
| Rebuild the full demo from the frozen release | `python -m src.visualization.visualize runs/demo-copy.html` |

### Historical evaluation

The [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) supplies daily value-weighted returns for five industry portfolios. Get the source directly from the publisher. The repository distributes aggregate historical results and charts only. The optional trial CSV contains synthetic paths only.

```sh
mkdir -p runs
curl --fail --location https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/5_Industry_Portfolios_daily_CSV.zip -o runs/industries.zip
python challenger.py --history runs/industries.zip --trials --out runs/reproduced
python -m src.attribution --study runs/reproduced --history runs/industries.zip --out runs/reproduced/attribution.json
python -m src.sensitivity --study runs/reproduced --history runs/industries.zip --out runs/reproduced/sensitivity.json
```

The reference archive used the October 2026 CRSP vintage. The publisher may revise prior returns. Compare the CSV fingerprint in `runs/reproduced/summary.json` with the one below before comparing results. A changed source is a new replication. Use that run’s own summary for its follow-ups.

| File | SHA-256 |
| --- | --- |
| Source ZIP | `5c06d24b3212e57f38428a2abf2869fcf61f674026b76faeba5f3c8ac8c3afa9` |
| CSV within ZIP | `69beb246520147263aaff21e896860ad9e16ac0df933d4e61290cfbed9bd13bb` |

### Train from scratch or resume

```sh
python challenger.py --seeds 7 19 43 71 101 --updates 240 --paths 1024 --test-seed 84621 --history runs/industries.zip --trials --out runs/refit
python challenger.py --from-run runs/refit --updates 20 --train-only --out runs/continued
```

Omit `--history runs/industries.zip` for a fully synthetic run. The challenger trains against the supplied, seed-matched [six-trader population](examples/study). Each checkpoint includes the optimizer and random state. `--updates` counts additional updates. Machine and library differences can affect floating-point results.

The [earlier study](docs/study.md) and its [notebook](notebooks/analysis.ipynb) remain available. Open **Research → Original six-trader study** or select **Settings → Population → Original six** in Replay. `python train.py --updates 2 --paths 8` builds a quick six-trader demo. The original v1 figures are in [results](results).

## Verify and explore

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check src tests train.py challenger.py
ruff format --check src tests train.py challenger.py
node tests/game.cjs demo.html
```

Node enables Python-to-browser parity tests and the standalone auction checks. If Playwright and Chrome are available, `node tests/browser.cjs demo.html` exercises playback, the challenge, counterfactuals, mobile layouts, research controls and CSV exports. For Jupyter, use [requirements-notebook.txt](requirements-notebook.txt). With [ReportLab](requirements-report.txt) available, `python -m src.visualization.report runs/paper-copy.pdf` renders the brief from the frozen study files.

| Area | Implementation or evidence |
| --- | --- |
| Simulator | [Price and depth paths](src/environment/market.py) · [Auction](src/environment/crossing.py) · [Portfolio accounting](src/environment/trading_env.py) |
| Learning | [Forecast](src/agents/regime.py) · [Actor and critic](src/agents/models.py) · [Training](src/league.py) |
| Evaluation | [Plan](docs/challenger-protocol.md) · [Model selection](docs/model-selection.md) · [Results](examples/challenger/summary.json) · [Retraining controls](docs/retraining-protocol.md) |
| Browser | [Offline builder](src/visualization/visualize.py) · [Policy inference](src/visualization/engine.js) · [Challenge](src/visualization/match.js) · [Research view](src/visualization/research.js) |
