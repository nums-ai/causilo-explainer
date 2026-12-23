# to_dataframe()

Turn one computed result into a detached pandas table. Use this to sort rows, filter candidates or export a CSV.

## Returns

A `DataFrame` whose shape follows the question.

- `FeatureEffects` One row per input feature.
- `GlobalEffects` One row per feature, split by group when requested. Use [distribution()](distribution.md) for the individual rows.
- `FeatureResponse` One row per tested value.
- `PartialDependence` One row per query, with grid points as columns.
- `WhatIf` One row per query and scenario.
- `ContextEffects` One row per removed training position, including errors.
- `ContextContributions` One row per attributed training position.
- `Counterfactuals` One row per match, with changes, prediction, distance and optional weighted cost.

## Scope

Call this on an analysis result such as `analysis.feature_effects()`. Use [to_dict()](to-dict.md) to export the entire view. Neither operation calls the model.

## Example

```python
edit = analysis.what_if({"visits": 7})
table = edit.to_dataframe()
print(table["prediction"].round(4).tolist())
```

```text
[0.4761]
```
