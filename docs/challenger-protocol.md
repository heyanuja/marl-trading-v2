# Challenger evaluation protocol

This is a development plan recorded before inspecting the new evaluation results. It is an internal protocol, with no external registration. The prior six-trader study stays available at [the six-trader report](study.md).

## Question

Can a policy that explicitly models persistence, trading costs and order latency improve on the frozen Growth PPO agent in the same market? A second question is whether the learned adjustment adds anything over its fixed, filtered starting rule.

## Population and comparisons

The two v2 policies keep their trained weights. Momentum, Contrarian, the original adaptive rule and Buy & hold keep their definitions. Regime PPO enters a seventh seat with the same endowment and limits. Market orders first cross at mid-price. Side-specific costs and depth apply to residual demand. Matched trades still pay the fee.

Compare net episode return, maximum drawdown, traded notional relative to account value, costs, cash weight and the amount internally matched. Report both immediate and one-step delayed execution. The second means a command chosen at the current quote is eligible at the next quote and earns the move after that. All accounts wait one step, including at the start. Any last pending instruction expires.

For the rule control, replace only the seventh seat with the filtered rule before its learned correction. The other six policies are held fixed and may react to their new fills. For a market-design control, rerun with the original book in which the two sides access outside depth separately.

## Development and evaluation split

- Use only synthetic data to fit the challenger. The new training streams use namespaces 10 and 11. These differ from the v2 streams and both evaluation streams.
- Develop on seed 7 and synthetic paths in namespace 9. Score configurations by mean net return minus 0.2 times mean maximum drawdown, averaged equally over the five scenarios and two timing conditions. Both quantities use fractions of starting value or running peak as appropriate. The coefficient is a design choice. Report the two components separately.
- Freeze one configuration and update budget across training seeds 7, 19, 43, 71 and 101. Use the matching original pair for each seed. No checkpoint selection on the final test set. The development seed is one of the five and should be identified as such.
- Test on fresh synthetic paths using namespace 12, seed 84621 and 1,024 paths per scenario. The same named scenarios as v2 are used. These draws are distinct from the first study. Average the five paired results for a path before resampling paths.
- Hold the entire historical evaluation out of design and training. Use the five value-weighted industry portfolio series in the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_5_ind_port.html), January 1960 through December 2025. Use the latest whole set of disjoint 96-session blocks, anchored at the end. Use all five industries together with equal starting allocations to cash and each industry. Reset positions and filter state between blocks. Quoted depth stays at its nominal value because the input includes returns only.
- The primary historical condition is one-step delayed execution. Also show immediate fills as a timing sensitivity. Include the passive comparator even when it wins. Report 95% percentile intervals using a circular block bootstrap with four consecutive 96-session windows per resampled block. They condition on these trained policies.
- This is a transfer test to different data, timing and asset count. Portfolio returns are historical, liquidity and fills are simulated. The published [source conditions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) allow summary statistics and figures. The source archive and daily series stay outside the project distribution.

The synthetic and historical averages remain separate. Neither this protocol nor favorable results would establish profitability in a live market.
