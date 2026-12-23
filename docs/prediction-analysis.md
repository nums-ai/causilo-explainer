# Prediction analysis

Use your own classifier or follow the [telecom quickstart](getting-started.md#fit-the-model). After fitting, set `X_train, y_train, customers = X, y, customer` for the single-row examples. For curves across multiple customers, use a batch with the same columns.

[Explore four real datasets](real-tables.md) to see which analyses suit different table shapes.

## Choose the fit

Start with a fitted Causilo classifier or regressor and a query DataFrame.

```python
from causilo_explainer import Explainer

analysis = Explainer(model).analyze(customers)
print(analysis.predictions)
print(analysis.usage())
```

This makes one prediction call, even if you already called `model.predict`.
For classification, `.probabilities` has one column per fitted class.
For regression it is None. Without training data, feature effects use
missing values by default. Supply explicit values for single-row sweeps
and counterfactual searches.

For training-row sensitivity, automatic grids and background examples, use
the same data you supplied to fit.

```python
explainer = Explainer(model, context=(X_train, y_train))
```

For feature attribution against a particular cohort, pass
`Explainer(model, reference=peers, reference_name="New customers")`.
The reference can be one row or a DataFrame with the query columns.
No training labels are required. With both `context` and `reference`,
the reference sets the feature baseline and the context supplies training rows.

If you fitted with counts, use
`Explainer(model, context=(X_train, y_train), sample_count=counts)`.
A removal drops all repetitions of the given original position.
Zero-count rows are excluded. Background sampling treats each active
row as one donor. When `max_context` sampled the fit, omit context.

The explainer copies the supplied data and reuses the full fit. Keep the
model and its settings unchanged. Create a new explainer after refitting.
Use unique feature names in training order and align Series indexes with
the training table. The explainer checks the feature count, available column
names and fitted classes. The first training-row analysis replays the full fit
with a private estimator on the queries and up to four probes. A mismatch
stops the analysis. Matching predictions cannot prove data identity.

For compatibility, `Explainer(model, X_train, y_train)` still fits a private
estimator. The original `.explain(X)` method is an alias for `.analyze(X)`.

## Select a score

```python
analysis = explainer.analyze(customers, class_label="churn")
print(analysis.scores)
one = analysis.row(0)
print(one.prediction)
```

Classification uses probabilities in the fitted model's class order.
A single row defaults to its predicted class. Use `.row(0, class_label="churn")`
to override the class for one row. For comparisons across rows, supply a
shared label to `analyze`. Regression
uses the model's mean prediction. Positions are zero-based and distinguish
rows with duplicate index labels. Each view has its own report. Computations
for the same row, class and settings are shared within the session.

## Compare groups

Use the [Credit setup](real-tables.md#tall) for this independent example. It creates a batch analysis and repayment groups for the same 16 sampled accounts as the [playground](tall.html#compare-groups).

```python
work = analysis.estimate_cost("global_effects")
report = analysis.global_effects(
    groupby=groups, max_scored_rows=work["rows_scored"]
)
print(report.summary)
print(report.by_group)
print(report.distribution("PAY_0"))
```

Rank features by mean absolute contribution and check the signed mean
for direction. Each group uses the same reference. Inspect `positions`
and group sizes before interpreting a small sample. To examine a pair,
add `interactions=[("PAY_0", "PAY_AMT2")]` to both calls. See
[global effects](reference/global-effects.md) for the calculation.

## Explore an input

Return to the telecom analysis from [Select a score](#select-a-score).

```python
curve = one.feature_response("Call Failure", [0, 2, 5, 10, 15])
print(curve.values, curve.predictions, curve.changes)
print(curve.to_dataframe())

response = analysis.feature_response("Call Failure", [0, 2, 5, 10, 15])
print(response.individual)  # Individual conditional expectations
print(response.average)     # Partial dependence

surface = analysis.feature_response({"Call Failure": [0, 5], "Tariff Plan": [1, 2]})
print(surface.average.unstack("Tariff Plan"))
```

The second example assumes `customers` has multiple rows. One row and one feature give a curve. Multiple rows or two features give
individual scores and their mean. Two axes form a Cartesian product.
If values are omitted, a single row uses up to nine observed training values
plus its current value. Multiple rows use up to nine observed query values.
A grid or scenario request defaults to 10,000 row-setting pairs.

## Compare specific changes

```python
offers = one.what_if(
    {"Prepaid": {"Tariff Plan": 1}, "Contract": {"Tariff Plan": 2}},
    validate_edit=lambda rows: rows["Tariff Plan"].isin([1, 2]),
)
print(offers.original)
print(offers.predictions)
print(offers.changes)
```

A flat mapping such as `{"Tariff Plan": 2}` creates one scenario called
`edited`. For one row and one scenario, read `.prediction` and
`.change`. Use the plural tables above for multiple results.
Each scenario starts from the original input. Supply scalar
values in existing columns. A validation callback receives a copy of the
edited table in scope and returns an aligned boolean Series. All rows of
all scenarios must pass before scoring.

## Search for a target

For this section and the sensitivity check, use the [Auto MPG setup](regression-guide.md#predict-the-first-test-car) and set `one = analysis`. Test whether a weight change alone raises the predicted score to 16 MPG.

```python
search = one.counterfactuals(
    target=16,
    direction="at_least",
    allowed_values={"Weight": [2000, 2500, 3000, 3500, 4000]},
)
print(search.candidates, search.n_evaluations, search.search_complete)
```

Use `at_most` for an upper bound. Pass `features=["Weight"]` to infer
candidate values from training data. Check whether holding other inputs
fixed is realistic. By default, matches rank by the number of changes and
normalized distance. To avoid considering cars heavier than the original,
supply a validation callback.

```python
search = one.counterfactuals(
    target=16, direction="at_least",
    constraints={"Weight": {"min": 2000, "max": 4000, "step": 500}},
    validate_edit=lambda rows: rows.Weight.le(car.Weight.iloc[0]),
)
print(search.to_dataframe(), search.n_rejected)
```

Unlisted features stay fixed. Costs weight normalized distance.
The default budget of 1,024 proposals counts cache hits and rejections.
An empty result describes only the evaluated grid. If the original already
meets the target and passes validation, the first candidate has no changes.

## Check context sensitivity

Would the decision change if one example were missing from the training data?
Pick a threshold in the same units as the score.

```python
check = one.context_sensitivity(threshold=16, max_evaluations=12, random_state=42)
print(check.prediction_range, check.max_abs_change)
print(check.threshold_crossings, check.n_rows_checked - check.n_invalid_rows)
print(check.removals)
```

Each removal starts from the original training table. A private estimator
fits the remaining rows. A second copy of the model may be loaded.
Without a threshold the method still reports the range and largest shift.

By default, contexts larger than the budget use a reproducible random
sample. Pass `row_positions=[0, 1, 2]` to audit specific examples or
`top_k=5` to search for unusually large changes. Check `search_complete`
and errors before interpreting the results. This [diagnostic](reference/context-sensitivity.md)
can reveal dependence on one example even when ground truth is unavailable.
Accuracy still requires evaluation against observed outcomes.

## Use the result

Each method returns computed data. Use the public fields directly in Python.
The following methods work on every result returned by an analysis.

```python
effects = one.feature_effects()
print(effects.baseline, effects.prediction)
print(effects.contributions)
print(effects.to_dataframe())
payload = effects.to_dict()
print(effects.to_json(indent=2))
effects.plot().save_html("effects.html")
```

| Result | Key fields | Rows in `to_dataframe()` |
| --- | --- | --- |
| `FeatureEffects` | `contributions`, `standard_errors` | One per feature |
| `GlobalEffects` | `summary`, `individual`, `by_group`, `interactions` | One per feature, split by group when requested |
| `FeatureResponse` | `values`, `predictions`, `changes` | One per tested value |
| `PartialDependence` | `individual`, `average` | One per query with grid points as columns |
| `WhatIf` | `original`, `predictions`, `changes` | One per query and scenario |
| `ContextSensitivity` | `prediction_range`, `max_abs_change`, `threshold_crossings` | One per displayed removal |
| `Counterfactuals` | `candidates`, `distances`, `search_complete` | One per match |

A one-row, one-feature sweep returns `FeatureResponse`. Other sweeps return
`PartialDependence`. For older code, `.result` still returns the original
data object (a DataFrame for the single curve). HTML helpers also still work.

## Share a snapshot

```python
snapshot = one.to_dict()
print(one.to_json(indent=2))
one.dashboard().save_html("analysis.html")
```

A session export includes predictions, class probabilities, usage and only
analyses completed in that view. Export `one` for work done on that row.
The latest scenario set, search, attribution and sweep per grid are retained.
The latest sensitivity check replaces the previous one in this view.
Selecting another row creates an independent view.

JSON preserves duplicate labels using separate `index` and `data` arrays.
Tables add `columns` and `column_names`. Non-string mapping keys use an
array of key/value records. Missing and non-finite numbers become null.
Exports omit the model, training data, HTML and internal search trace.
Review query labels, group labels, reference names, edits and results before sharing.

Every input comparison holds the fit fixed. The row session reuses
matching input edits, feature attribution and prior removals. A new edit can
replay the entire original query batch to preserve its size and order.
Use `analysis.usage()` to see cumulative prediction calls, scored rows,
subset fits, cache hits for edits, attribution and removals, and elapsed
model time in seconds. Row views share these counters.
The browser changes only the view. Call Python again for new predictions.

The HTML contains displayed inputs, row labels, predictions and evaluated
edits. Display a public description of a removed row with
`one.dashboard(context_labels={0: "Training car 1"})`. Other rows
show only their position and score by default. Review these values before
sharing. Charts and tables run offline with JavaScript enabled. For a host that
renders scripts, use `one.dashboard().to_html(fragment=True)`.
