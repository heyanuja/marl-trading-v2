# Can the trader choose its forecast using only past prices?

This exploratory extension follows the refill experiment. On that test, Horizon PPO tended to gain in trends and lose in reversals. That pattern suggested combining the two learned traders. The scenario label is hidden from both of them.

## Policy

Use the two trained policies from the same seed. Give each the current portfolio, market observations and actual pending order of the single combined trader. Regime PPO receives the one-move forecast and Horizon PPO receives the four-move forecast. For each asset compute

```text
command = (1 − w) × Regime command + w × Horizon command
```

Both commands have already passed through tanh. Apply the existing order threshold once to their combination, then send it to the same auction. This requires two forward passes and no additional training. A constant mixture controls for the cost and extra capacity of running two policies.

## Development results

Use stream `[19, 5897, scenario_index]`, 128 new paths per scenario, 96 steps and five training seeds under delayed execution and 25% refill. Average paired upward and downward jumps as in the [refill protocol](refill-protocol.md). Choose the highest development score within each family, using mean return minus 0.2 times mean maximum drawdown. This is the same penalty used in the original model selection.

| Weight on Horizon PPO | Return | Drawdown | Score |
| --- | ---: | ---: | ---: |
| Trend probability | 1.196% | 2.318% | 0.732% |
| **Trend / (trend + reversal)** | **1.215%** | **2.293%** | **0.756%** |
| One minus reversal probability | 1.183% | 2.238% | 0.736% |
| 0% | 1.113% | 2.195% | 0.675% |
| 25% | 1.095% | 2.099% | 0.675% |
| **50%** | **1.095%** | **2.072%** | **0.681%** |
| 75% | 1.098% | 2.113% | 0.676% |
| 100% | 1.104% | 2.238% | 0.657% |

The chosen adaptive weight divides the estimated trend probability by the combined probabilities of trend and reversal. Weak evidence still raises the order threshold. No policy can see the true state, the next move or the other agents’ pending orders.

## Frozen evaluation

- Test only the winning adaptive mixture, the 50/50 mixture, Regime PPO and Horizon PPO. Include the fixed one-move forecast and passive holding for context. Run each policy in a separate seven-seat auction with identical starting conditions and opponents. Reuse the passive seat from the Regime PPO auction.
- Use fresh stream `[20, 5897, scenario_index]`, 1,024 paths per scenario, three assets, 96 steps and seeds 7, 19, 43, 71 and 101. Use the same paired shock design as development. No development paths enter this estimate. Do not retune the weights on this sample.
- The primary endpoint is the adaptive mixture minus the 50/50 mixture on the development score, with one-step delay and 25% refill. Also report net returns, drawdowns, costs, turnover, average cash and the difference from each constituent. Other timing and refill combinations are descriptive.
- Use 2,000 paired bootstrap draws stratified by scenario, averaging fits within each path first, from stream `[21, 5897, scenario_index]`. Report conditional 95% percentile intervals and per-fit differences in return. These are synthetic experiments. There is no historical retest.

This design records the development results before evaluating the new test stream.
