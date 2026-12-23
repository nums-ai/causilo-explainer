# analyze()

Predict a batch once and retain the scores. Each subsequent method runs only when you call it.

## Parameters

- `X` `DataFrame` One or more query rows with unique feature names in training order. Duplicate row labels are supported.
- `class_label` `Hashable` Fitted class whose probability to explain. A single row defaults to its predicted class. Set a shared label to compare multiple rows. Omit for regression.
- `query_position` `int` Zero-based position to focus after predicting the whole batch. Omit to keep all rows visible.
- `shapley` `FeatureShapley` Optional [attribution settings](feature-shapley.md) for local and global effects. Omit when supplying a reference to `Explainer` or a quality preset to an analysis method.
- `feature_labels` `Mapping[Hashable, str]` Display names for charts. Keep using the original column names in Python.

## Returns

[PredictionAnalysis](prediction-analysis.md) with predictions, optional class probabilities and an empty history of analyses. The alias `explain()` accepts the same arguments.

## Input checks

An empty table, mismatched schema, unknown class or a class label on a regression model raises `ValueError`. Call [row()](row.md) to focus on a different query without another model call.

## Example

```python
analysis = explainer.analyze(
    customer, class_label="churn"
)
print(f"{analysis.prediction:.2%}")
```

```text
50.41%
```
