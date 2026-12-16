# Model selection record

This choice precedes the held-out synthetic and historical evaluations. See the [protocol](challenger-protocol.md), [development table](../examples/challenger/development.csv) and [sweep code](../src/selection.py).

## Decision

Use **H at update 240** for each of the five training seeds. Freeze the Growth and Defensive PPO checkpoints for the corresponding seed. Train the seventh seat on synthetic paths only. Use a downside penalty of 0.18, one-step latency in half of training batches in expectation, a prior multiplier of 6, and a 0.9 inventory baseline weight. The model receives the latency indicator and its pending order.

## Development evidence

Development used training seed 7, 192 paths per scenario in stream `[9, 337, scenario_index]`, both latencies and equal scenario weights. We explored eight configurations. The comparable checkpoints were 240 and 480 updates. The candidate list was adaptive. Other intermediate returns and training traces were inspected during development. These are selection scores, not estimates of out-of-sample performance.

| Candidate | Updates | Immediate net | Immediate drawdown | Delayed net | Delayed drawdown | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H | 240 | 3.340% | 3.293% | 1.199% | 2.086% | 1.732% |
| G | 240 | 3.415% | 3.407% | 1.220% | 2.554% | 1.721% |
| C | 480 | 3.154% | 2.536% | 1.297% | 2.756% | 1.696% |

The score is the average net episode return minus 0.2 times the average maximum drawdown. The lead over G is about 0.01 percentage points on these paths, too small to support a claim of superiority. The choice follows the recorded rule. Report both the winning and losing comparisons on held-out paths.

## Reproduction

`python -m src.selection runs/selection.csv` fits all eight candidates using the frozen opponents. Supply a fresh output file. The inventory baseline in G and H subtracts a discounted projection of exogenous price moves onto the inventory held **before** the action. The term is used for the policy update after a training rollout has completed. It does not change the critic target, the inputs at decision time or the performance accounting. This is a training heuristic for an exogenous tape. An order that changed future mid-prices would invalidate the action-independence argument.
