# Can a simpler policy learn to handle the wait?

This is an exploratory replication planned **after** the main study and the frozen-policy sensitivity checks. Those checks hid information at evaluation time. They left open whether a policy could adapt if trained without that information. We also have no matched training comparison for the regime filter or the inventory baseline across all five seeds.

## Frozen design

Keep the selected Regime PPO model, the original six opponents and the 240-update budget. Pair each control with the same starting weights, order limits, trading costs, simulated shocks, depth, lag schedule and training seed as the challenger. Retrain each control for seeds 7, 19, 43, 71 and 101. Each replaces the seventh seat in a separate market. All other policies decide again.

| Training condition | Change from Regime PPO |
| --- | --- |
| Timing hidden | Zero the delay and pending-order fields and always supply the one-step forecast. The actual auction still applies the sampled delay. |
| Rolling forecast | Give the actor and critic constant initial regime probabilities, including a weak-signal probability of 0.5 for the order threshold. Replace the last input and action prior with the adaptive rule’s forecast, adjusted for the known horizon. Keep the multiplier at 6. |
| No inventory baseline | Set the inventory credit weight to zero. This equals development candidate F. |

Keep observation dimensions fixed. The rolling forecast is **b × r** with immediate execution and **b² × r** with delayed execution, using the original adaptive rule’s bounded persistence estimate and latest move in log percent. This comparison changes the forecast and its uncertainty filter together. Timing hidden removes explicit inputs. A trader may still infer delay from fills. No control receives its own tuning sweep.

## Evaluation

- Use fresh synthetic paths from stream `[15, 28061, scenario_index]` with 1,024 paths for each of the same five scenarios. Average the matched crash and rally versions of each shock path before aggregation. Include the original one-sided crash mix for comparison. The shared paths make these two mixes dependent.
- Focus on **one-step delay with balanced shocks**. Include immediate execution as a secondary condition. Report mean net return, mean maximum drawdown, costs, and Regime PPO minus each retrained policy in percentage points. Include the fixed filter, which has no learned adjustment, and Growth PPO as additional references.
- Show each paired training-seed gap. For descriptive 95% intervals, average seeds within path, then take 2,000 stratified paired bootstrap draws from `[16, 28061, scenario_index]`. No multiplicity correction. These intervals condition on the fitted models, including the development seed.
- Reuse the simulator and training draws. Only the evaluation paths are new. Keep every result, leave the deployed agent unchanged, and do not use historical returns in this extension.
