# row()

Focus on one original query. This reuses the prediction and creates a fresh analysis view.

## Parameters

- `position` `int` Zero-based position in the original query batch. This works even when multiple rows have the same index label.
- `class_label` `Hashable` Override the current class. Without a selection, classification uses the predicted label for this row. Omit for regression.

## Returns

A [PredictionAnalysis](prediction-analysis.md) with one visible query. Reading it needs no inference. An out-of-range position raises `ValueError`.

## Keep the view

Each view has an independent report. Keep the same view for exports and [dashboard()](dashboard.md). Reopening a row shares completed computations for the same class and settings. All views share [usage()](usage.md) counters.

## Example

```python
pair = pd.concat([customer, customer])
batch = explainer.analyze(pair)
one = batch.row(1, class_label="stay")
print(f"{one.prediction:.2%}")
```

```text
38.50%
```
