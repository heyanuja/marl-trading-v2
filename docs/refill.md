# Does a longer forecast help when liquidity takes time to return?

**Only in some markets.** With immediate execution, Horizon PPO earned 0.39 to 0.48 percentage points more per episode than Regime PPO. With both a one-step wait and slow replenishment, the difference was −0.012 points. The interval includes zero, and only two of five training seeds favored Horizon PPO.

[Try the paired market](https://heyanuja.github.io/marl-trading-v2/#lab?market=trend&path=3&delay=1&refill=25&horizon=1) · [Design written before fitting](refill-protocol.md) · [Aggregate results](../examples/refill/summary.json) · [Evaluation code](../src/refill.py)

## What changed

The original market replenishes all outside liquidity at each step. In the new setting, external trades draw down the next quote. If one side uses the whole outside book, the next step starts at **25%** of the usual depth. Two quiet steps bring it to **44%**, then **58%**. Orders that match directly between traders leave outside depth untouched. Every trader sees the available quote before deciding. Exogenous mid-prices keep the same price path across comparisons.

Regime PPO estimates the first move a new position can earn. Horizon PPO adds up to four expected log moves after the fill, stopping at the last price. It also trains with both refill rates. Both policies can change their orders every step. The [protocol](refill-protocol.md) gives the forecast recursion and the exact refill equation.

## Where the difference disappears

Mean returns are net of fees, spread and impact over 96 steps. Each difference is Horizon PPO minus Regime PPO in percentage points. Each model trades in its own auction against the same six policies. As orders change, competitors’ fills and the subsequent quotes can diverge.

| Execution | Refill | Horizon PPO | Regime PPO | Paired difference [95% interval] | Seeds ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 100% | 4.66% | 4.18% | +0.484 [+0.434, +0.536] | 3/5 |
| Immediate | 25% | 2.40% | 2.02% | +0.386 [+0.341, +0.433] | 4/5 |
| One-step delay | 100% | 1.86% | 1.77% | +0.095 [+0.057, +0.135] | 2/5 |
| **One-step delay** | **25%** | **1.30%** | **1.31%** | **−0.012 [−0.038, +0.017]** | **2/5** |

The last row was the primary test. In that setting the longer-horizon trader gained 0.37 points in trending markets and lost 0.39 points in mean-reverting ones. That split is exploratory. The paired gaps for seeds 7, 19, 43, 71 and 101 were +0.121, +0.607, −0.390, −0.256 and −0.141 points. A narrow path interval can coexist with disagreement across training runs.

## Separate the training changes

All learned policies received the same 240 updates and training paths at each seed. The two intermediate policies change just one part of the original training design. A fixed rule uses the filtered forecast and order threshold without the neural correction. The table shows the primary setting.

| Policy | Net return | Mean max drawdown | Costs / starting wealth | Mean cash |
| --- | ---: | ---: | ---: | ---: |
| Regime PPO | 1.31% | 2.27% | 0.34% | 81.1% |
| Four-move forecast only | 1.09% | 2.11% | 0.34% | 85.3% |
| Mixed refill training only | 1.23% | 1.95% | 0.36% | 84.8% |
| Horizon PPO, both changes | 1.30% | 2.32% | 0.41% | 82.7% |
| Fixed one-move rule | 1.97% | 6.94% | 0.35% | 31.9% |
| Fixed four-move rule | 1.88% | 7.11% | 0.41% | 31.2% |
| Buy & hold | 0.53% | 7.70% | 0.00% | 25.0% |

The fixed one-move rule earned the highest return here and took roughly three times Regime PPO’s drawdown. On the earlier development score, return minus 0.2 × drawdown, Horizon PPO trailed Regime PPO by 0.021 points [−0.048, +0.009]. The penalty reflects a modeling choice. Regime PPO remains the default.

## Evidence and limits

Each setting reuses the same 5,120 new simulated paths, with 1,024 per scenario. Crash and rally variants share the underlying innovations and count together as one shock path. We average over the five trained populations on each path before drawing 2,000 paired bootstrap samples within scenarios. Intervals condition on those fitted populations. Secondary comparisons are descriptive. No multiple-testing adjustment was made.

The **Lab** uses the original 60 example paths, including downward shocks, for interactive inspection. Its averages can differ substantially from this study. The refill process is a modeling assumption. There is no new historical test or live execution evidence here.

## Reproduce

Use the environment in the [README](../README.md). Evaluate all saved policies and retain path-level outcomes with

```sh
python -m src.refill --from-run examples/refill --out runs/refill-eval --trials --jobs 3
```

Omit `--from-run examples/refill` and choose a new output path to retrain all 15 new fits. Use `--paths 8` for a quick check. The four optional NumPy archives each include the five scenario arrays in **training seed × path × policy × metric** order. The `seeds`, `arms` and `metrics` arrays label those axes. Returns, cash, drawdown and cost are fractions. Turnover is cumulative traded notional divided by pre-trade account value at each step.
