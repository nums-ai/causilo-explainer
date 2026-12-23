# PredictionAnalysis

Inspect predictions and request additional analyses from the object returned by [analyze()](analyze.md).

## Properties

- `predictions` `Series` Predicted class labels or regression means for the visible rows.
- `probabilities` `DataFrame | None` Probabilities in fitted class order. Regression returns `None`.
- `class_label` `Hashable | None` The selected class. Unfocused classification batches can have no selection.
- `scores` `Series` Probabilities for the selected class or regression means. Choose a common class first for a classification batch.
- `prediction` `float` Score of a single focused query. Use [row()](row.md) to choose one from a batch.

## Scope

[global_effects()](global-effects.md), [what_if()](what-if.md) and [feature_response()](feature-response.md) support batches. Local feature attribution, context sensitivity and counterfactuals require one query. The original score stays fixed throughout.

## History

[dashboard()](dashboard.md) and [to_dict()](to-dict.md) include work completed in this view. Row views share cached computations and [usage()](usage.md) counters while keeping independent histories. Use [estimate_cost()](estimate-cost.md) before expensive calls.

## Example

```python
print(analysis.predictions.iloc[0])
print(analysis.class_label)
print(round(analysis.prediction, 4))
```

```text
churn
churn
0.5041
```
