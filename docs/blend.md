# Can a trader tell which forecast to trust?

The [liquidity study](refill.md) left a puzzle. Forecasting four moves helped during trends and hurt during reversals. We knew the regime labels after the experiment. A trader has to decide before seeing the next price.

[Explore the results](https://heyanuja.github.io/marl-trading-v2/#liquidity?test=blend) · [Run the blend](https://heyanuja.github.io/marl-trading-v2/#lab?market=trend&path=3&delay=1&refill=25&mix=adaptive) · [Read the test plan](blend-protocol.md) · [Inspect the results file](../examples/blend/summary.json)

## The comparison

Both policies see the same account and market history. Regime PPO predicts the first move the order can earn. Horizon PPO uses up to four moves. The **adaptive blend** gives the longer forecast more weight when a trend looks more likely than a reversal. Its rival is a **50/50 blend** of the same two trained policies. Each blend runs both models once per step.

For example, suppose the filter assigns 60% probability to a trend, 20% to reversal and 20% to weak evidence. Horizon gets 60 / (60 + 20) = 75% of the combined command. The weak-evidence estimate still controls how large a command must be to reach the market. Each policy is evaluated on the actual portfolio and pending order. The blend sends one order per asset.

[![The adaptive and equal blends on the same replay. The two bars below the chart show policy weights and current liquidity.](adaptive-replay.png)](https://heyanuja.github.io/marl-trading-v2/#replay?market=rotation&path=5&step=51&delay=1&refill=25&mix=adaptive&seat=7&solo=1)

## What held up

We chose the adaptive weight and its constant rival on 640 development paths. The [design and selection results](blend-protocol.md) were recorded before testing on 5,120 new paths. The primary test used delayed execution and 25% refill. The primary score subtracts 0.2 times maximum drawdown from net return.

**The adaptive blend gained 0.062 percentage points on the score** [95% interval +0.048, +0.077]. It earned 0.107 points more after costs [+0.094, +0.122] and took 0.227 points more drawdown. The score improved on all five fitted populations. The adjustment for drawdown is a modeling choice, so the raw measurements matter too.

| Policy | Net return | Mean max drawdown | Cost / initial equity | Average cash | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive blend | 1.312% | 2.34% | 0.41% | 81.4% | 0.843% |
| 50/50 blend | 1.205% | 2.12% | 0.36% | 83.5% | 0.781% |
| Regime PPO | 1.226% | 2.25% | 0.34% | 81.4% | 0.777% |
| Horizon PPO | 1.210% | 2.28% | 0.41% | 82.9% | 0.754% |
| One-move fixed rule | 1.622% | 6.92% | 0.35% | 32.4% | 0.238% |
| Buy & hold | 0.309% | 7.73% | 0.00% | 25.1% | −1.236% |

The fixed rule earned the highest return. Its drawdown was almost three times the adaptive blend’s. The learned traders held most of their accounts in cash. The comparisons use a fresh test sample, so the same agent has different averages in the [earlier study](refill.md).

## Where the gain came from

For each row, the numbers are adaptive minus 50/50, in percentage points. Each scenario contributes 1,024 independent price paths before averaging over training seeds. The two shock directions share innovations and count together.

| Simulated market | Net return gap | Score gap |
| --- | ---: | ---: |
| Regime shifts | +0.157 | +0.106 |
| Trending | +0.166 | +0.088 |
| Mean reversion | +0.171 | +0.147 |
| Paired crashes and rallies | +0.055 | −0.012 |
| Pure noise | −0.013 | −0.021 |

The aggregate gain came from the three markets with persistent patterns. The adaptive blend lost ground on noise. Its extra drawdown outweighed the return benefit under paired shocks. With immediate execution and slow refill, Horizon PPO alone earned 0.028 points more than the adaptive blend.

[![The four timing and refill conditions alongside the market and training-seed breakdowns.](blend-results.png)](https://heyanuja.github.io/marl-trading-v2/#liquidity?test=blend)

## What this cannot establish

The simulator deliberately generates predictable price patterns. The filter approximates those patterns and may fail in another market. Paired intervals use 2,000 bootstrap draws within scenarios and condition on the five trained populations. Other timing, refill and policy comparisons are descriptive. Only the original seven-trader population has a [historical transfer test](transfer.md). No real orders were submitted.

## Reproduce

From the [project environment](../README.md#reproduce-the-results), run either stage independently. Both use the saved checkpoints. The second command retains the four sets of path-level results for inspection.

```sh
python -m src.blend --development --out runs/blend-development
python -m src.blend --out runs/blend-eval --trials --jobs 2
```

In each archive, every scenario has dimensions **training seed × price path × policy × metric**. The axis labels live in `seeds`, `arms` and `metrics`. Use `--paths 8` for a small evaluation. The [Lab](https://heyanuja.github.io/marl-trading-v2/#lab?market=trend&path=3&delay=1&refill=25&mix=adaptive) is a separate, interactive subset of the original synthetic study.
