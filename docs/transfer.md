# When orders wait

**Can a trader predict the move it actually gets to earn?**

[Offline demo](../demo.html#research) · [Research brief](../output/pdf/when-orders-wait.pdf) · [Analysis notebook](../notebooks/transfer.ipynb) · [Frozen results](../examples/challenger/summary.json) · [Reproduction](../README.md#reproduce-the-results)

Regime PPO beat the original Growth PPO by **1.96 percentage points** on synthetic paths with a one-step execution delay. The largest gain came in markets where price moves tended to reverse. A fixed rule using the same forecast did about as well as the learned policy in those markets. On historical industry returns the two PPO policies finished within **0.02 points** of one another. Buy-and-hold finished first.

This is a study of forecast horizon, exposure and competition for liquidity. Mid-prices are external to the traders. Every fill, including those in the historical evaluation, comes from the simulator.

## 1. Which price change does an order earn?

Suppose a price rises, then tends to reverse. Buying at the current quote exposes the buyer to the expected reversal. If the order waits until the next quote, the reversal has already happened by the time the buyer gets the asset. A second reversal would point the other way.

| At the quote | Immediate orders | Delayed orders |
| --- | --- | --- |
| t | Decide and clear | Decide and queue |
| t + 1 | Mark the new inventory | Recheck limits and clear the queued order |
| t + 2 | Two moves since purchase | First move earned by the new inventory |

Each trader observes completed price changes, its own inventory, previous fills, the current quote and costs. Everyone submits before seeing the next move. All seven share the same timing. A delayed instruction specifies a fraction of account value, so its dollar size is determined when eligible. There are no initial pending orders. Instructions still waiting at the final mark expire.

### The auction

Each account starts with $10,000 split evenly among cash and the available assets. Orders are capped at 15% of account value per asset per step. Sellers cannot short. Buyers can spend cash plus the guaranteed proceeds from simultaneous sales. The exchange computes this conservative floor from outside depth, worst-case costs and competing offers. Additional proceeds settle into cash.

Opposing orders cross at mid-price in proportion to each side’s eligible demand. All fills incur a 2 basis point fee. The remaining imbalance competes for outside liquidity of $3,000 per asset scaled by the public depth multiplier. Outside fills also pay a 2 basis point half-spread and 12 basis points times the fraction of depth consumed. One basis point equals 0.01%.

In the delayed synthetic mix, **46.96%** of filled account volume matched internally. This counts both participating accounts. The browser’s **Order flow** diagram counts a matched transfer once. Turning matching on raised Regime PPO’s mean return by **0.54 points** [0.52, 0.56] compared with the [earlier external-only book](study.md). The replay includes follow-on changes to cash, positions and subsequent actions. That difference is broader than a fee saving.

[![A single asset auction. Sellers and buyers meet at mid before the imbalance reaches outside liquidity.](order-flow.png)](../demo.html#replay)

## 2. What the agent learns

Growth PPO and Defensive PPO retain the weights from the [original six-trader study](study.md). Momentum, Contrarian, the adaptive persistence rule and Buy & hold complete the original population. Regime PPO trains against those six frozen policies. Their parameters stay fixed, but their actions can change as they receive different fills. The three learned traders have separate objectives and networks.

**Forecast.** The [online filter](../src/agents/regime.py) tracks reversal, weak signal and trend using coefficients φ = (−0.45, 0, 0.45). It scales completed log returns by a moving volatility estimate, clips extreme observations, and accounts for a common correlation of 0.25 in the likelihood. It assumes that assets share a latent state. The transition matrix is fixed. The simulator never provides the state label to the actor.

Let **p** be the predicted probabilities for the next move, **T** the transition matrix and **r** the latest asset move in log percentage points. The immediate forecast is **(p · φ) r**. The delayed forecast is **[p · (φ ⊙ Tφ)] r**, where ⊙ multiplies corresponding elements. This is an approximate model of the simulation. Its weak-signal probability also controls how much evidence the agent requires before trading.

**Policy.** A shared encoder processes each asset and pools features across the portfolio. Six fields augment the original 15 per asset. They contain three state probabilities, delay, pending order and forecast. At evaluation the command is `tanh(6 × forecast + learned adjustment)`. It passes through a no-trade threshold of `min(0.8, 0.10 + 0.40 × p_weak + 0.015 × (fee_bps + half_spread_bps))`. Commands inside the threshold become zero. Larger magnitudes are scaled linearly to a maximum of one. The fixed filtered rule has the same inputs and threshold with the learned adjustment set to zero.

**Training.** Each update samples 32 markets of 96 steps. Training varies fees and depth, occasionally uses pure noise, mirrors some price paths in log space and samples a one-step delay in half the batches in expectation. A centralized critic sees peer summaries. The deployed actor uses its own and public information. The objective uses the percentage log change in wealth minus 0.18 times the squared negative part of that change.

PPO updates the sampled continuous command before the deterministic gate. During training only, a baseline subtracts from the actor advantage 0.9 times the discounted log-price moves on the inventory held before the command, with decay 0.65. This uses completed training trajectories. Its rationale depends on the external price path being independent of the current action. It leaves the critic target alone. See the [training code](../src/league.py), [PPO implementation](../src/agents/ppo_agent.py) and [causality tests](../tests/test_league.py).

### Selection and evaluation split

The [protocol](challenger-protocol.md) and [model selection record](model-selection.md) were written before the primary evaluation. These are internal records. Development on seed 7 explored eight designs at 240 and 480 updates. Its score averaged net return minus 0.2 times maximum drawdown over both delays and five scenarios. Design H at 240 updates edged G by about 0.01 points on the development sample. We froze H and its budget for seeds 7, 19, 43, 71 and 101, including the development seed. Growth PPO had trained for 400 updates with immediate fills.

Training, development and testing use distinct random streams. The held-out synthetic set uses 1,024 paths of three assets for each scenario. It models correlated shocks and time-varying volatility. The shock scenario has a downward jump followed by reduced liquidity and higher volatility. The noise scenario has zero conditional expected simple return by construction. See the [generator](../src/environment/market.py).

## 3. Primary comparisons

Returns below are mean net gains over 96 steps. Differences are in percentage points (pp), calculated before rounding. Each delay column in the following figure shows the difference between Regime PPO and Growth PPO on identical paths.

![The delayed advantage concentrates in reversals. Growth PPO does better in trends. The delayed historical interval spans zero.](transfer-effects.png)

| One-step delay | Regime PPO | Growth PPO | Fixed filter | Regime − Growth | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regime shifts | +2.16% | −0.31% | +2.49% | +2.47 pp | [+2.24, +2.70] |
| Trending | +3.07% | +4.16% | +4.03% | −1.09 pp | [−1.28, −0.90] |
| Reversals | +2.48% | −3.97% | +2.60% | +6.46 pp | [+6.20, +6.69] |
| Flash crash | −0.81% | −2.45% | −5.58% | +1.64 pp | [+1.39, +1.89] |
| Pure noise | −0.13% | −0.43% | +0.20% | +0.30 pp | [+0.23, +0.37] |
| **Equal mix** | **+1.36%** | **−0.60%** | **+0.75%** | **+1.96 pp** | **[+1.86, +2.05]** |
| Historical | +0.40% | +0.42% | +2.67% | −0.02 pp | [−0.39, +0.37] |

The fixed filter replaces seat seven in a separate simulation. In delayed reversals, the gap against that rule was −0.11 points [−0.28, +0.06]. The timing-aware forecast captures much of the benefit in this setting. Across the full mix, adding the learned adjustment helped by +0.61 points [+0.45, +0.76]. Its advantage came mainly from losing less in crashes.

All five fits finished ahead of Growth PPO under delayed synthetic execution, by 1.61 to 2.23 points. Mean maximum drawdown was 2.68% for Regime PPO and 5.18% for Growth PPO. Turnover was 7.97× versus 12.10× and costs were 0.55% versus 1.07% of starting value. With immediate fills, the mean return difference shrank to +0.14 points [+0.09, +0.19]. One seed favored Growth PPO.

### How to read the intervals

The [evaluation](../src/league_benchmark.py) averages each paired difference across training seeds within each path. It resamples paths within each synthetic scenario 2,000 times and forms percentile intervals with equal scenario weights. The historical test resamples circular blocks of four consecutive windows. This preserves some local dependence in returns. It cannot absorb all secular changes across decades.

A path shared by five fits still counts as one path. Intervals condition on the actual fitted agents. They exclude uncertainty from model selection, other training seeds and the choice of simulator. Subgroup intervals are descriptive, with no multiple-comparison adjustment.

## 4. What transferred?

The historical test uses daily value-weighted [five-industry portfolio returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_5_ind_port.html) from the Kenneth R. French Data Library. We reserved this evaluation for the frozen design. The [reader](../src/history.py) selects January 1960 through December 2025, drops two leading sessions to anchor at the end, and constructs 173 nonoverlapping windows of 96 returns from January 6, 1960 through December 31, 2025.

All accounts and filters reset between windows. Each sleeve, including cash, starts at one sixth of wealth. Cash earns zero. Industry returns form hypothetical total-return indices. Quoted outside depth stays constant because the source has no order book. Industry count, covariance, persistence, exposure and trading assumptions can all affect the result. These figures do not represent a continuously invested, executable portfolio.

| Trader, one-step delay | Net return | Mean max drawdown | Mean cash | Cost |
| --- | ---: | ---: | ---: | ---: |
| Buy & hold | +3.86% | 7.18% | 16.4% | 0.00% |
| Momentum | +2.44% | 6.19% | 28.8% | 0.52% |
| Adaptive rule | +2.19% | 5.77% | 38.4% | 0.64% |
| Contrarian | +1.84% | 6.77% | 50.4% | 0.38% |
| Growth PPO | +0.42% | 3.62% | 73.3% | 0.96% |
| Regime PPO | +0.40% | 2.23% | 83.8% | 0.38% |
| Defensive PPO | −0.09% | 1.61% | 92.3% | 0.68% |

The challenger trailed Buy & hold by **3.45 points** [−4.40, −2.53] and its fixed filter by **2.27 points** [−3.03, −1.49]. The high cash weight also reduced drawdowns. This is a material trade-off because training penalized downside while the table ranks by net return.

### Where the money went

The [follow-up decomposition](attribution.md) values holdings at the post-auction quantity and pre-move price, relative to starting wealth. Multiplying by the next simple return and subtracting costs recovers account profit. The difference against Buy & hold reconciles on every window.

| Contribution | Change in the delayed historical return gap |
| --- | ---: |
| Average dollars exposed to the market | −3.108 pp |
| Timing of deviations from that exposure | +0.038 pp |
| Relative asset selection | −0.003 pp |
| Fees, spreads and impact | −0.381 pp |
| **Total** | **−3.454 pp** |

The split uses the full-sample average exposure for interpretation. The timing term includes price-driven changes to dollar holdings. These accounting identities do not identify a causal effect of changing the cash weight.

## 5. Exploratory checks

The following experiments were prompted by the primary findings. The [first follow-up](sensitivity-protocol.md) retained the original fitted models and price paths. It changed one market assumption or one seat and allowed the other traders to respond.

**When the clock is hidden.** With actual settlement delayed, feeding the trained policy its immediate-execution inputs lowered mean synthetic return by 2.04 points [1.96, 2.12]. This intervention changes the forecast horizon, pending-order feature and delay indicator together. It can put a model in states it rarely saw during training. The same intervention on historical windows gave a much smaller difference of +0.09 points [−0.30, +0.45] in favor of the informed policy.

**A simpler forecast.** A rolling persistence coefficient b can turn the original one-step forecast b × r into b² × r for delayed orders. The challenger beat this fixed rule by 1.22 points [1.08, 1.36] in the synthetic mix but lagged by 2.61 points on the industry portfolios.

**Changing the shocks.** We kept background innovations and liquidity paths paired, checked pre-event holdings and replaced the jump. Even the no-jump arm keeps the subsequent liquidity drought. In the balanced mix we average the two signs within each shock path before resampling. Removing shock paths instead gives each remaining scenario a weight of one quarter.

![The sign of the learning effect reverses when both jump directions are equally likely.](transfer-shocks.png)

The delayed advantage over Growth PPO remained +1.58 points with balanced shocks. Against the **same filter without learning**, the gap reversed to **−0.58 points** [−0.74, −0.42]. A favorable comparison against one older policy is insufficient evidence for the neural adjustment itself.

## 6. Can a simpler policy learn to handle a delay?

Masking inputs during evaluation alone could penalize an agent that has learned to rely on them. We therefore [specified a second experiment](retraining-protocol.md) and trained 15 new agents. For each change, we paired five initializations, training market streams, latency schedules, opponents and the 240-update budget with the original challenger. Each variant inherited H’s other settings. The controls had no independent tuning sweep.

The new evaluation used 5,120 fresh synthetic paths. We gave the crash and rally variants equal weight within the shock scenario and kept the other four scenarios at 20% each. The original fitted agents remained fixed. This is a check on fresh random draws from the same generator. It leaves the primary and historical evaluations intact.

| Delayed execution, balanced shocks | Net return | Mean max drawdown | Regime PPO minus this policy, 95% interval |
| --- | ---: | ---: | ---: |
| Regime PPO | +1.67% | 2.63% | — |
| Timing hidden throughout training and testing | +0.22% | 3.65% | +1.45 pp [+1.38, +1.52] |
| Rolling forecast and constant uncertainty | +1.36% | 2.29% | +0.31 pp [+0.27, +0.35] |
| No inventory baseline in training | +1.60% | 2.56% | +0.07 pp [+0.05, +0.10] |
| Fixed filter | +2.28% | 7.14% | −0.61 pp [−0.76, −0.45] |
| Growth PPO | +0.03% | 4.91% | +1.65 pp [+1.55, +1.74] |

![The timing-aware agent leads across all five training seeds with a delay. The rolling forecast wins four of five times when orders execute immediately.](transfer-seeds.png)

**Timing information mattered most.** All five seeds favored the challenger over the rival that learned without the clock, the outstanding command or the two-step forecast. Replacing the filter with a rolling forecast had a smaller effect and the comparison reversed with immediate fills. The average gain from the inventory baseline was only 0.07 points under delay and seed-level differences ranged from −0.65 to +0.57. A narrow interval over price paths can coexist with sensitivity to training initialization.

**The learning trade-off replicated.** Regime PPO trailed the fixed rule on all five seeds with balanced shocks. Its mean maximum drawdown was 4.51 points smaller, calculated before rounding. On the one-sided crash mix the learned correction regained a 0.57-point lead. How desirable that exchange is depends on the objective. The [saved controls and complete results](../examples/retrained) include both timing conditions, both shock mixes and individual scenarios.

## 7. Limits and related work

- The regime model encodes a structural feature of the price generator. Even fresh paths share that structure. The fixed rule and tests outside the generator help bound the claim.
- The auction models temporary execution costs and scarce depth. There is no limit-order queue, permanent price formation, asynchronous news or exchange calibration. [ABIDES](https://arxiv.org/abs/1904.12066) provides a contrasting discrete-event market design.
- The update follows [Schulman et al. on PPO](https://arxiv.org/abs/1707.06347). Centralized training and decentralized actors draw on [Yu et al.](https://arxiv.org/abs/2103.01955). Here each trader has its own objective. The project studies competition between trained and fixed policies, with no claim of equilibrium.
- Five fits are a modest sample. The separate per-seed results and paired intervals reflect the evaluation concerns in [Agarwal et al.](https://arxiv.org/abs/2108.13264). A stricter transfer study would reserve another data source before testing a new design.

[Read the evaluation plan](challenger-protocol.md) · [Inspect individual fits and results](../examples/challenger) · [Run the experiments](../README.md#reproduce-the-results)
