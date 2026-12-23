# context_effects()

Remove one training row at a time and measure the change in a single prediction. Supply the original training context to [Explainer](explainer.md).

## Parameters

- `row_positions` `Sequence[int]` Unique zero-based training positions, in the order you want to inspect. A removal drops all repetitions of that position. Zero-count rows are excluded. Omit for automatic selection.
- `top_k` `int` Rank individual removals by absolute score change. Use this or explicit positions. With no options, show up to eight rows. For eight or fewer active rows the default keeps training order.
- `max_evaluations` `int` Limit the combined group and individual checks. The default search budget is the larger of 32 and `top_k`. Explicit positions check exactly those rows. Verification is separate.
- `random_state` `int` Nonnegative seed for a bounded search.

## Returns

`ContextEffects` contains the original `prediction` and a `removals` table. Each row reports the prediction after removal, its change from the full fit and any `error`.

Check `n_rows_checked` against `n_context_rows`. A true `search_complete` means every active row was attempted. `n_invalid_rows` and `n_invalid_groups` count failed checks. Invalid rows appear last in a ranking when there are fewer than `top_k` valid results.

## Search coverage

When the budget covers the context, every row is checked. When at least a quarter fits, the search samples individual rows without replacement. With larger contexts and enough budget, it screens random groups, splits promising groups and reserves checks for exploration. `n_groups` counts these screening fits.

All displayed changes come from individual removals. Group effects can cancel. With partial coverage, a larger effect may exist outside the checked rows. Increase `max_evaluations` to the active row count for a full ranking.

## Reading a change

A negative change means removing that row lowered the score. Check `error` for a subset that cannot be fitted, such as a classifier left with only one class. For additive row contributions, use [context_contributions()](context-contributions.md).

## Model work

The first training-row analysis checks the supplied context on a separate estimator. This may load a second copy of the model. Removals reuse the private estimator and cache completed scores across views. Your original estimator keeps its full fit.

## Example

```python
result = analysis.context_effects([0, 1, 2])
rows = result.removals
for i, change in rows.change.items():
    print(f"Row {i}  {change * 100:+.2f} pp")
```

```text
Row 0  -24.25 pp
Row 1  +4.00 pp
Row 2  +13.85 pp
```
