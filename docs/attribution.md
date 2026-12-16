# Where did the return gap come from?

This follow-up was designed after seeing the [frozen results](../examples/challenger/summary.json). The largest historical discrepancy was the challenger’s cash weight. We investigate the association with an exact, retrospective decomposition. This analysis does not alter the training decision, trading policy or evaluation periods.

For each account, step and asset, let **h** be the dollar holding after the auction but at the old mid, divided by starting account value. Let **r** be the next simple asset return. The contribution to net return is **h × r** less trading costs divided by starting account value. Cash earns zero. This uses dollars relative to the original endowment so contributions add across the episode even when account values differ.

Subtract a comparator’s holdings from Regime PPO’s holdings. Call this vector **d**. Let **D** be its sum over assets, **m** the equally weighted mean of next asset returns, and **B** the average of D across all steps, paths and seeds in the selected sample.

| Component | Computation before averaging paths and seeds |
| --- | --- |
| Average exposure | Sum **B × m** over steps |
| Exposure timing | Sum **(D − B) × m** over steps |
| Asset selection | Sum **d × (r − m)** across assets and steps |
| Costs | Comparator cost minus Regime PPO cost |

The sum equals the paired difference in final net returns. Validate that identity on every path. Use the same paired resampling scheme as the main test and recompute B inside each bootstrap draw. Show comparisons with buy-and-hold, Growth PPO, and the same filtered rule without the learned adjustment.

The split uses a hindsight mean for explanation only. The timing component includes price-driven changes in dollars held and differences across episodes. The exposure component includes accumulated gains or losses. The chosen equal-weight return defines the allocation benchmark. These are accounting contributions, not causal estimates or tradable strategies.
