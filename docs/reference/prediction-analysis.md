# PredictionAnalysis

Inspect predictions and request additional analyses from the object returned by [analyze()](analyze.md).

## Properties

- `predictions` `Series` Predicted class labels or regression means for the visible rows.
- `probabilities` `DataFrame | None` Probabilities in fitted class order. Regression returns `None`.
- `class_label` `Hashable | None` The selected class. Unfocused classification batches can have no selection.
- `scores` `Series` Probabilities for the selected class or regression means. Choose a common class first for a classification batch.
- `prediction` `float` Score of a single focused query. Use [row()](row.md) to choose one from a batch.

## Scope

[what_if()](what-if.md) and [feature_response()](feature-response.md) support batches. Attribution, context effects and counterfactuals require one query. The original score stays fixed throughout.

## History

[dashboard()](dashboard.md) and [to_dict()](to-dict.md) include work completed in this view. Row views share [usage()](usage.md) counters and keep independent histories.

## Example

```python
print(analysis.predictions.iloc[0])
print(analysis.class_label)
print(round(analysis.prediction, 4))
```

```text
churn
churn
0.615
```
