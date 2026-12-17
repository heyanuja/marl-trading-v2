# Does PPO improve a simple trading rule?

A simulation study of growth, downside risk and competition for liquidity

[Explore the six-trader results](../demo.html#benchmarks) · [Results with confidence intervals](../examples/study/benchmark.json) · [Executable analysis](../notebooks/analysis.ipynb)

In the current demo, select **Settings → Population → Original six** for these replay paths. The [seven-trader study](transfer.md) uses a new path set and a different auction.

## Finding

A learned adjustment to a simple rule helped most when the market sold off. Across five equally weighted market types, Growth PPO earned 3.44% per episode and the adaptive rule earned 2.76%. Their paired difference was **+0.68 percentage points** with a 95% path-bootstrap interval of **[+0.56, +0.80]**. Removing the crash scenario reduced the gap to **+0.01 points**, with an interval of **[−0.11, +0.12]**.

The distinction matters because the two strategies carried different amounts of risk. The trained growth agent held about twice as much cash as the rule before a shock. A matched experiment reversed the sign of the jump, and the relative performance reversed with it.

All numbers below are for a specified synthetic environment. A step has no calendar interpretation. The study does not establish expected returns on financial instruments.

## 1. What was compared?

Six accounts trade simultaneously. They start with $10,000 each, split equally between cash and three assets priced at $100. Each agent submits three simultaneous orders every step. The market runs for 96 steps.

| Strategy | What determines the order? |
| --- | --- |
| Growth PPO | A learned change to the adaptive rule, trained on changes in log portfolio value |
| Defensive PPO | The same architecture with its own weights and an extra penalty on squared downside moves |
| Momentum | The hyperbolic tangent of a fast exponentially weighted mean of past returns |
| Contrarian | The negative of the momentum order |
| Adaptive rule | A rolling estimate of the persistence of returns, multiplied by the latest move |
| Buy & hold | No orders, keeping its starting cash and asset units |

The adaptive rule is an intentionally strong comparator. It sees the same persistence signal used in the actor, and that signal matches a structural property of the price generator. The two PPO traders can reduce a proposed order, amplify it, or reverse its sign.

## 2. Held-out results

Mean net return over a full episode, after all fills and costs. Each cell averages five trained populations on the same 1,024 paths for that row. The six traders in a population interact. Even a fixed rule can receive different fills across training seeds.

| Scenario | Growth | Defensive | Momentum | Contrarian | Adaptive | Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regime shifts | 3.91% | 2.51% | 1.62% | −3.01% | 4.04% | 0.41% |
| Trending | 10.41% | 7.57% | 7.22% | −8.96% | 9.52% | 0.38% |
| Mean reversion | 3.16% | 1.63% | −4.32% | 2.10% | 3.71% | 0.05% |
| Flash crash | 0.39% | 0.98% | −4.07% | −12.51% | −2.99% | −7.46% |
| Pure noise | −0.67% | −0.37% | −0.84% | −0.78% | −0.51% | 0.03% |

![Growth PPO leads after a crash, has a smaller lead in trending markets and trails in reversals. The intervals cross zero on noise and regime shifts.](paired-effects.png)

The following paired effects are in percentage points of final net return. Values are calculated before rounding. The last two columns apply to Growth PPO.

| Scenario | Growth minus adaptive | 95% interval | Shared minus separate depth | With minus without rule prior |
| --- | ---: | ---: | ---: | ---: |
| Regime shifts | −0.14 | [−0.37, +0.13] | −1.45 | +0.22 |
| Trending | +0.88 | [+0.58, +1.18] | −2.90 | +0.11 |
| Mean reversion | −0.56 | [−0.68, −0.42] | −2.05 | +1.10 |
| Flash crash | +3.38 | [+3.04, +3.71] | −2.08 | +0.10 |
| Pure noise | −0.16 | [−0.40, +0.08] | −0.25 | +0.04 |

**Risk.** Across the equal mix, mean maximum drawdown was 3.59% for Growth, 1.23% for Defensive and 6.84% for the adaptive rule. The corresponding average cash weights were 66.3%, 90.3% and 33.4%. Defensive earned 2.46% per episode. Its lower drawdown came with substantially lower exposure. The two agents also have independent initializations, so the observed difference cannot be attributed solely to the penalty.

**Competition.** Giving each agent a full, independent book raised Growth’s mean return in all five scenarios. Sharing liquidity cost 1.74 points on average. This comparison includes changed execution prices, incomplete fills and subsequent policy responses. It does not separate those channels.

**Prior.** We retrained both learned seats with the same inputs but removed the additive rule from the action mean. Across the equal mix the rule prior added 0.32 points to Growth. The comparison changes the whole learned population, including which orders compete for the book.

**Noise.** All active policies lost money on average in the zero-drift control. The simulator offers predictable structure in several other scenarios. Those large positive returns should be read in that context.

## 3. What if the crash went the other way?

This follow-up is exploratory. For each of the 1,024 crash paths, we kept the initial prices, shock time, random innovations, volatility process and depth identical. We replaced the negative jump in log price with zero or a positive jump of the same magnitude. The return process carries that change into subsequent steps. The post-event liquidity contraction and higher volatility remain in all three versions.

We measured cash immediately after the event-step trades at the old mid, before the new price was shown. Growth held **69.48%**, Defensive **89.51%** and the adaptive rule **36.27%**. The evaluator checks that each account’s pre-event cash weight is identical in every matched version.

| Jump | Growth | Defensive | Adaptive | Growth minus adaptive | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 0.39% | 0.98% | −2.99% | +3.38 pp | [+3.04, +3.71] |
| Removed | 3.56% | 2.15% | 3.74% | −0.18 pp | [−0.58, +0.19] |
| Up | 7.73% | 3.56% | 11.90% | −4.18 pp | [−4.70, −3.70] |

![Growth PPO and Defensive PPO both beat the adaptive rule on crashes and earn less in the matching rally.](matched-jumps.png)

The pattern is consistent with reduced exposure cushioning losses and limiting upside. It gives no evidence that a trader knew the direction of a future surprise. The actors can learn that sell-offs occur during a range of episode times in training. The test leaves room for timing effects, different allocations across assets and different responses after the event.

In **Replay → Flash crash**, switch between the three jumps. The white dotted line traces the selected account under the standard crash settings. **Inject shock** is a separate, manual intervention. It cuts all prices by 8% at step 58 and reduces depth to a quarter for the next eight trades. Manual changes never enter the benchmark.

## 4. Market model

### Price paths

The [generator](../src/environment/market.py) evolves a correlated log-return process. Each asset’s random shock combines 0.5 times a common Gaussian factor with √0.75 times independent Gaussian noise. The update is

```text
r[t] = phi[t] * r[t−1] + shock[t] + jump[t] − variance[t] / 2
mid[t+1] = mid[t] * exp(r[t])
variance[t+1] = clip(0.08 * 0.01² + 0.82 * variance[t] + 0.10 * shock[t]², 0.005², 0.03²)
```

The noise control fixes variance at 0.01², sets persistence and jumps to zero, and has zero conditional expected simple return. Trend persistence is uniform from 0.32 to 0.58. Mean reversion uses the corresponding negative range. Regime shifts start randomly and switch sign with probability 0.045 at each step. On crash paths persistence is 60% of the positive coefficient. A common downward jump of 0.055–0.105 log units occurs between 30% and 70% of the horizon. Volatility innovations scale up by 1.8 and depth falls to 22% of normal for the next 12 steps.

The market maker supplies a separate bid and ask ladder. Its depth on each side is $3,000 times a quoted multiplier drawn uniformly from 0.65 to 1.35 before any shock adjustment. All traders see the current quote. They cannot see the next price or the scenario label.

### Execution and accounting

The [auction](../src/environment/trading_env.py) caps each signed order at 15% of current account value per asset. Sales are limited by inventory, then cleared proportionally within each side and asset. Bids can use settled sale proceeds and are scaled together to reserve the maximum possible cost. Unspent cash remains in the account. There are no shorts, loans, interest payments or end-of-episode liquidation.

For eligible dollar requests totaling Q and quoted depth D, the fill fraction is min(1, D/Q) when Q is positive. Execution charges are 2 basis points of fees, 2 of half-spread and 12 × min(1, Q/D) of temporary market impact. One basis point is 0.01%. A competitive outside account supplies or absorbs the fills. The six accounts therefore do not form a closed, zero-sum exchange.

Every step satisfies the accounting identity

```text
change in account value = sum(new units * change in mid) − execution costs
```

An account cannot raise the value of its unsold inventory by submitting a large bid. Cross-agent interaction comes from scarce liquidity, costs and observed order flow. Mid-price dynamics are exogenous. The model has no resting limit orders, queue priority, persistent market impact, latency or calibration to a specific exchange.

## 5. Learning method

We use a [PPO](https://arxiv.org/abs/1707.06347) update with [generalized advantage estimation](https://arxiv.org/abs/1506.02438). The design borrows centralized training with decentralized policies from [multi-agent PPO](https://arxiv.org/abs/2103.01955). Unlike the cooperative tasks in that paper, these accounts have individual objectives and separate neural networks.

Each asset has 15 inputs including portfolio and cash weights, lagged log returns in percent, fast and slow averages, a volatility estimate, lagged covariance, depth, prior use of both sides, own last fill, costs, time remaining and a pooled persistence forecast. The forecast multiplies the latest return by a clipped exponentially weighted estimate of the lag-one coefficient, pooled across assets. The update uses a 0.90 decay and 0.10 denominator regularizer. All features use information available before the next mark.

The [actor](../src/agents/models.py) encodes each asset with the same 32-unit layer. It concatenates each embedding with the mean over assets and scores an adjustment. This [set-based design](https://arxiv.org/abs/1703.06114) makes reordering the assets reorder the actions. The critic also receives the peers’ mean holdings, cash fractions and previous fills. Those inputs are absent from the exported actors.

```text
Adaptive rule      action = tanh(2 * forecast)
Guided PPO         action = tanh(2 * forecast + learned adjustment + exploration noise)
Direct control     action = tanh(learned adjustment + exploration noise)
Growth utility     g = 100 * log(next NAV / current NAV)
Defensive utility  g − 0.65 * min(g, 0)²
```

Exploration noise is zero for evaluation. During training a Gaussian sample is squashed with tanh. The code stores its latent action and computes a stable change-of-variables correction. Each joint action has one log probability. Advantages are computed down the time axis with terminal value zero at the finite horizon.

| Setting | Value |
| --- | --- |
| Training seeds | 7, 19, 43, 71, 101 |
| Updates per pair | 400, final checkpoint, no selection on test performance |
| Batch per update | 32 markets × 96 steps per trader |
| Training mix | 45% shifts, 20% trending, 15% reversion, 15% crashes, 5% noise |
| Optimizer | Adam, learning rate 0.001, gradient norm cap 0.5 |
| Discount and GAE decay | 0.99 and 0.85 |
| PPO | Clip 0.2, up to 4 epochs, minibatch 512, entropy weight 0.003, KL threshold 0.02 |
| Evaluation | Seed 14057, 1,024 independent paths within each of five scenarios |

## 6. Interpretation and reproducibility

Test paths use new random streams with a separate namespace from training. Exploratory pilot runs informed the feature design. The final five scenario templates also occur in training. These are held-out draws from the simulator. Transferring to a market with different mechanisms is a separate question.

For a comparison, subtract the two outcomes on the same path within each training seed, then average over seeds. Bootstrap these path averages 1,000 times. Intervals report the 2.5th and 97.5th percentiles. The crash-share slider resamples within each scenario before reweighting the five means. These intervals condition on the fitted models. They do not capture all training uncertainty or adjust for multiple comparisons. The equal-mix Growth advantage ranged from 0.44 to 0.95 percentage points across the five fits.

The dashboard shows mean maximum drawdown measured from each account’s running peak including its starting balance. Turnover sums absolute filled mid-notional divided by pre-trade value. Costs divide total fees, spread and impact by starting value. Unfilled volume measures the share of eligible notional lost to depth limits. The 10th percentile pools individual episode outcomes across seeds and paths.

### Reproduce the numbers

```sh
python train.py --from-run examples/study --updates 0 --paths 1024 --test-seed 14057
```

The [study directory](../examples/study) contains all ten checkpoints, the pairing manifest and [summary](../examples/study/benchmark.json). The command regenerates the 153,600-row primary panel, matched-event summaries and self-contained HTML. The compressed CSV has one row per scenario, training seed, zero-based path and trader. Effects are signed fractions, so multiply them by 100 for percentage points. The alternate jumps are in the JSON’s `events` section and are excluded from the five-scenario panel. UI path 01 corresponds to CSV path 0. CPU and library differences may affect floating-point results.

### Why the old result changed

The [original implementation](https://github.com/heyanuja/marl-trading/tree/a9a91797a7b8584dd3a96b41439c4e3996e8fe3b) trained one account. NumPy action batches could be reduced to the first agent, a Gaussian policy could exceed its declared bounds, and PPO subtracted a length-T vector from a T-by-1 column. That broadcast a per-sample comparison into a T-by-T matrix. It also added total wealth on every step. An idle $10,000 account in a flat market would score $960,000 over 96 steps that way. In v2 its net return is zero. See the [market tests](../tests/test_market.py), [policy tests](../tests/test_agents.py) and [browser parity tests](../tests/test_browser_engine.py).
