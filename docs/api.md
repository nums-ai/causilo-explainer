# API reference

All public result types are importable from `causilo_explainer`.
See [Getting started](getting-started.md) for a runnable example.

## Explainer

`Explainer(model, *, context=None, sample_count=None)`

Supply a fitted Causilo classifier or regressor. Optional context is the
original pair of features and targets. Pass counts only with context.
The legacy positional form `Explainer(model, X_train, y_train)` fits a
separate estimator.

`analyze(X, *, class_label=None, query_position=None, shapley=None, feature_labels=None)`

Returns a **PredictionAnalysis**. Supply a query DataFrame, an optional
output class, a zero-based row position, a [FeatureShapley](feature-shapley.md)
configuration or a mapping of display labels. The alias `explain` also works.

## PredictionAnalysis

| Member | Output |
| --- | --- |
| `predictions` | Series of labels or regression means |
| `probabilities` | Class probability table or None |
| `scores` | Selected class probabilities or regression scores |
| `row(position, class_label=...)` | Independent view of one query |
| `prediction` | One score in the focused view |
| `usage()` | Shared counts and model time |
| `to_dict()`, `to_json(indent=...)` | Predictions and completed work in this view |

## Analysis methods

| Call | Result |
| --- | --- |
| `feature_effects()` | FeatureEffects |
| `feature_response(feature, values=None)` | FeatureResponse or PartialDependence |
| `what_if(scenarios)` | WhatIf |
| `context_effects(row_positions=None)` | ContextEffects |
| `context_contributions(reference_positions=...)` | ContextContributions |
| `counterfactuals(target=..., allowed_values=...)` | Counterfactuals |

All results provide `to_dataframe()`, `to_dict()`, `to_json()` and `plot()`.
See [output fields](prediction-analysis.md#use-the-result) and
[search budgets](prediction-analysis.md#search-for-a-target).

## PredictionDashboard

`analysis.dashboard(context_labels=None)` combines completed work.
`result.plot()` shows one result. Both return a dashboard with
`to_html(fragment=False)` and `save_html(path, fragment=False)`.
The optional context label mapping uses original training row positions.
Include only information suitable for everyone who will receive the file.
