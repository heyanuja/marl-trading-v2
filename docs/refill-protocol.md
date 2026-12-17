# When a busy market takes time to refill

The original market gives every asset a new supply of outside liquidity each step. Does looking further ahead help a trader when a large fill leaves less available on the next step? This follow-up uses fresh simulated draws. The original studies, trained agents and published historical comparison stay fixed.

## Market

Each asset begins with an available fraction **a = 1**. Multiply the original outside depth quote by **a**. Measure **u** as the larger fraction used on the two outside sides of the book, after matching and capped at one. The next fraction is

```text
a_next = r + (1 − r) × a × (1 − u)
```

At **r = 1**, the original market fully refreshes. At **r = 0.25**, using all available outside liquidity leaves a quarter of the next normal quote. With no outside trade the missing fraction falls by a quarter each step. Internal matches consume no outside liquidity. The two sides draw on a common refill process per asset. This is an idealized liquidity constraint with exogenous mid-prices. The refill rate has no empirical calibration.

## Trader

Regime PPO currently forecasts the first price move it can earn. Horizon PPO sums the next four earnable conditional log moves, stopping at the episode boundary. Both use the same causal three-state filter. For state coefficients **φ** and transition matrix **T**, start with **c₁ = φ**, then **cₖ₊₁ = φ ⊙ (T cₖ)**. Multiply each coefficient by the current filtered state probabilities and the latest observed log return. For a delay of one step, start the sum at **c₂**. The sum is a trading signal. The agent can trade again at each step.

Keep the actor, critic, PPO budget, risk penalty, inventory baseline and order threshold unchanged. No price or return from the future enters the actor. Each policy replaces seat seven in a fresh copy of the seven-trader auction. The other six traders decide again.

| Fitted policy | Forecast horizon | Training refill |
| --- | ---: | --- |
| Original Regime PPO | 1 | Full |
| Longer forecast only | 4 | Full |
| Refill training only | 1 | Half the episodes at 25%, half at full refill in expectation |
| Horizon PPO | 4 | Same mixture |

Use seeds 7, 19, 43, 71 and 101. Train each new fit for 240 updates, with the same starting weights, training tapes, delay schedule and six opponents as the original fit at that seed. Draw the refill choice separately from the preceding training decisions. Include the one-move and four-move fixed forecasts with the same order threshold and no learned correction. Reuse the passive account in the original auction.

## Evaluation

1. The primary comparison is **Horizon PPO minus original Regime PPO** in mean net episode return after trading costs, with a one-step delay and 25% refill. Report each policy’s mean maximum drawdown, average cost, turnover, return and cash share. Also report the paired gap on the earlier development score, net return minus 0.2 times maximum drawdown.
2. Evaluate all four combinations of immediate or delayed execution and full or 25% refill. Report the matched controls and per-seed differences even if the new policy loses. Use seat seven’s outcomes from each policy’s own auction.
3. Use stream `[17, 73933, scenario_index]` with 1,024 paths per scenario, three assets and 96 steps. Average crash and rally outcomes for the two versions of each shock path before pooling. Weight each of the five scenarios equally. Keep these paths separate from all prior evaluation sets. There is no tuning on these draws and no new historical evaluation.
4. Compute paired 95% percentile intervals from 2,000 stratified bootstrap draws using `[18, 73933, scenario_index]`. Average the five training fits on each path first. Reuse the same path indices for both sides of each comparison. The intervals are conditional on these five fits. Secondary comparisons are descriptive, with no multiplicity adjustment.

This plan was written after seeing the earlier results and before training the three new conditions. The Lab’s 60 paths are illustrations from the first study and use its original downward jumps. They do not enter this follow-up.
