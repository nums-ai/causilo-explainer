# context_effects()

Remove one training row at a time and measure the change in a single prediction. Supply the original training context to [Explainer](explainer.md).

## Parameters

- `row_positions` `Sequence[int]` Unique zero-based positions in the training table. Defaults to the first eight active rows in order. A removal drops all repetitions of that position. Zero-count rows are excluded.

## Returns

`ContextEffects` contains the original `prediction` and a `removals` table. Each row reports the prediction after removal, its change from the full fit and any `error`.

## Reading a change

A negative change means removing that row lowered the score. Check `error` for a subset that cannot be fitted, such as a classifier left with only one class. For additive row contributions, use [context_contributions()](context-contributions.md).

## Model work

Each new removal fits a separate estimator, which can load a second copy of the model. Repeated removals in the same view use cached results. Your original estimator keeps its full fit.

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
