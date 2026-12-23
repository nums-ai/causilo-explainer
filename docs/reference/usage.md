# usage()

Measure cumulative model work for a prediction and all of its row views. Calling this method makes no additional predictions.

## Returns

A fresh dictionary of counters and elapsed model time.

- `prediction_calls` Successful calls to the underlying prediction function.
- `rows_scored` Total input rows across those calls, including replayed queries.
- `subset_fits` Fits for training context subsets.
- `verification_fits` Full-context fits to check borrowed training data before analyzing training rows.
- `replay_checks` Original-batch retries for small differences in masked predictions.
- `cache_hits` Reused edits, attributions, interaction lookups or training-row results.
- `model_seconds` Elapsed time spent in model operations, in seconds.

## Measuring a method

Preview a request with [estimate_cost()](estimate-cost.md). To measure actual work, take snapshots before and after the operation and subtract the counters. A single edit can replay the entire original query batch. See [inference costs](../troubleshooting.md#which-calls-run-inference).

## Example

```python
work = analysis.usage()
print(work["prediction_calls"])
print(work["rows_scored"])
print(work["subset_fits"])
```

```text
1
1
0
```
