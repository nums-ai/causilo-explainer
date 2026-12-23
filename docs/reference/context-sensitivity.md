# context_sensitivity()

Check whether removing a single training example changes a prediction enough to affect your decision. Supply the original `context=(X, y)` to [Explainer](explainer.md) and select one query.

## Parameters

- `row_positions` `Sequence[int]` Audit specific zero-based positions in training order. Removals drop all repetitions of a position. Zero-count positions are excluded.
- `top_k` `int` Search for the largest absolute shifts and show up to this many rows. Use either explicit positions or a ranked search.
- `max_evaluations` `int` Positive budget for individual and group checks. Defaults to 32 for sampling, at least 32 for ranking, or the number of explicit positions. The one-time verification fit is separate.
- `random_state` `int` Nonnegative seed for sampling or screening.
- `threshold` `float` Optional decision cutoff. Scores at or above the cutoff are on the same side. Use a probability from 0 to 1 for classification or a score in prediction units for regression.

## Returns

`ContextSensitivity` describes valid individual removals only. Each check starts with the original context and a separate estimator. The caller's model keeps its fit.

- `prediction` is the original score. `prediction_range` gives the minimum and maximum scores after removal.
- `max_abs_change` is the largest absolute difference from the original. `most_influential_position` identifies the lowest original position tied for that change, or `None` if no score changed.
- `threshold_crossings` counts removals that moved the score to the other side of `threshold`. It is `None` when no threshold was requested. The table adds `crossed_threshold` for each removal when a cutoff is supplied. Failed checks have a missing flag. Changing only the cutoff reuses the same model scores.
- `removals` and `to_dataframe()` show the original position, new prediction, signed change and any error. A positive change means removing the row raised the score.
- `n_rows_checked` counts individual attempts. Subtract `n_invalid_rows` for the valid count. `search_complete` requires valid scores for every active training row. With no valid scores, the range, maximum shift and crossing count are all `None`.

## Coverage

By default, inspect every active row if it fits the budget. Otherwise sample uniformly without replacement. For a complete check, set `max_evaluations` to the number of active rows.

With `top_k`, large contexts can use group removals to find promising candidates. `n_groups` and `n_invalid_groups` report screening attempts and failures. The summary includes every valid individual check before the table is truncated. Screening may miss influential rows and favors large shifts. Avoid treating crossing counts as population rates.

## Interpretation

This measures dependence on the supplied training data. A narrow range cannot establish that a prediction is accurate. A large shift can justify checking a training label or investigating whether similar examples are rare.

## Example

```python
check = analysis.context_sensitivity([0, 1, 2], threshold=0.5)
low, high = check.prediction_range
print(f"{low:.2%} to {high:.2%}")
print(f"Largest shift {check.max_abs_change * 100:.2f} pp")
print(f"Crossings {check.threshold_crossings}")
```

```text
37.25% to 75.35%
Largest shift 24.25 pp
Crossings 1
```
