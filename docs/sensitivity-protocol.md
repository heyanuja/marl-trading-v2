# Follow-up checks for the delay result

These are exploratory questions motivated by the completed [seven-trader results](../examples/challenger/summary.json). The challenger stays frozen at H, update 240. The follow-up reuses the same paths so changes are paired. It cannot provide an independent confirmation.

## Does the policy benefit from knowing the delay?

For delayed orders only, feed the frozen Regime PPO actor the observations it would receive under immediate execution. Set delay and pending instruction to zero and supply the one-step forecast. Leave the true queue and settlement timing unchanged. Measure Regime PPO minus this timing-blind version. The change tests the timing inputs together on the same trained network.

## Would a simple correction to the adaptive rule suffice?

Replace only seat seven with a modified adaptive rule. Use the same bounded rolling coefficient b and previous log move r as the original adaptive rule. At immediate execution, submit tanh(2br). Under a delay, use tanh(2b²r). This is a deliberately simple correction to the horizon of a first-order autoregression. No learned weights, Markov filter or order threshold. Both versions of the adaptive rule also trade alongside the original rule in seat five. Fills may change for all traders.

## Would the comparison survive positive surprises?

Repeat the synthetic study for the following mixes under each execution schedule.

1. Keep the standard equal mix including the one-sided sell-off.
2. Omit the entire shock scenario and weight the other four equally.
3. Keep the shock scenario but set its jump to zero, preserving the post-event liquidity drought.
4. Replace the crash with an equally sized positive log-price jump.
5. Give the up and down jumps equal weight within the shock scenario. Average each matched pair before resampling.

Keep innovations, initial conditions and event locations fixed. Validate identical positions and cash before the jump. Reuse the same 2,000 paired path-bootstrap draws within each scenario. Report the gaps against Growth, the fixed filtered rule, the simple horizon correction and, where applicable, the timing-blind challenger. Show the delayed comparison on the original historical windows as well. All choices are now fixed for this follow-up.
