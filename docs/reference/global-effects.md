# global_effects()

See which features matter across predictions and whether their contributions differ by group. Choose a common `class_label` for a classification batch.

## Parameters

- `groupby` `Hashable | Series` Optional query column or Series aligned to the full original query index. Repeated labels match by position. Missing group labels form their own group.
- `quality` `str` Use `"fast"`, `"balanced"` or `"high"` for the [feature estimator](feature-effects.md). Omit for default or custom Shapley settings.
- `max_samples` `int | None` At most 32 queries by default. Pass `None` to include every query. Sampling is uniform without replacement across the batch. A focused view includes only its selected query.
- `random_state` `int` Nonnegative seed for query sampling. The selected positions stay in query order. This seed does not change the reference or permutation orders.
- `interactions` `Sequence[tuple]` Optional pairs of distinct input features. Each pair measures a joint replacement contrast against the same reference.
- `max_scored_rows` `int` Reject the request before inference if its [cost bound](estimate-cost.md) exceeds this many additional rows.

## Returns

`GlobalEffects.summary` ranks features by mean absolute contribution. The signed mean, 10th and 90th percentiles and fraction positive show how effects vary. For probabilities, multiply contributions by 100 for percentage points.

- `individual` contains signed contributions in sample order. [distribution()](distribution.md) joins a feature to its observed values.
- `positions` identifies sampled queries out of `n_queries`. Check group sizes in `n`. Small groups can be absent from a sample.
- `by_group` and `interactions_by_group` split the summaries by group. `to_dataframe()` returns `by_group` when grouped and `summary` otherwise.
- `interactions` summarizes only the requested pairs. The dashboard lets you switch between contributions and interactions.

## Pair interactions

For features A and B, calculate `score − score_without_A − score_without_B + score_without_both`. Each masked score averages over the reference, using one donor row for both hidden values. This is a mixed difference at the observed input. It can differ from a Shapley interaction index, which averages across other coalitions. Neither establishes causality.

## Example

```python
customers = pd.DataFrame({
    "visits": [3, 7, 9, 13, 20, 5],
    "tickets": [4, 2, 1, 1, 0, 2],
})
batch = explainer.analyze(customers, class_label="churn")
result = batch.global_effects(
    groupby=customers.visits.gt(7),
    quality="balanced",
    interactions=[("visits", "tickets")],
)
for row in result.summary.itertuples():
    print(f"{row.feature} {row.mean_abs_contribution * 100:.2f} pp")
print(f"Mean absolute interaction {result.interactions.iloc[0].mean_abs_interaction * 100:.2f} pp")
```

```text
tickets 12.95 pp
visits 3.82 pp
Mean absolute interaction 4.05 pp
```
