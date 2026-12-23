# estimate_cost()

Preview the upper bound on extra model work before you start. Calling this method never fits a model or runs inference.

## Parameters

- `method` `str` Use `"feature_effects"`, `"global_effects"`, `"context_effects"`, `"context_contributions"`, `"feature_response"`, `"what_if"` or `"counterfactuals"`.
- `quality` `str` Match the attribution preset you plan to run. Omit when using the default or custom settings.
- `max_evaluations` `int` Proposal or fit budget. For edits and grids, pass the number of settings times the number of visible rows for a tighter bound.
- `row_positions` `Sequence[int]` Explicit removals for [context_effects()](context-effects.md).
- `top_k` `int` Number of training examples to rank in a context search. A counterfactual output limit has no effect on inference cost.
- `random_state` `int` Reuse the same sampling or search seed as the intended call.
- `max_samples` `int | None` Maximum number of global queries. Use `None` for all rows.
- `interactions` `Sequence[tuple]` Feature pairs for [global_effects()](global-effects.md).
- `reference_positions` `Sequence[int]` Fixed reference subset for [context_contributions()](context-contributions.md).
- `n_permutations` `int` Number of sampled orders for training-row attribution. Omit for exact enumeration.

## Returns

A dictionary containing `rows_scored`, `prediction_calls`, `subset_fits` and `verification_fits`. Compare it with changes in [usage()](usage.md). Actual work can be smaller because of early stopping, repeated masks, rejected edits and cache hits.

## What counts

A focused edit may replay the entire original query batch. Feature attribution reserves an original-batch retry for a small numerical discrepancy. Context verification may add one full fit plus predictions on the original queries and up to four probe rows. No wall-clock estimate is implied.

## Example

```python
bound = analysis.estimate_cost("feature_effects", quality="balanced")
print(bound["rows_scored"], bound["prediction_calls"])
effects = analysis.feature_effects(quality="balanced", max_scored_rows=100)
print(effects.estimator)
print(analysis.estimate_cost("feature_effects", quality="balanced")["rows_scored"])
```

```text
38 2
exact
0
```
