# Prediction analysis

Use your own model, choose a score and decide which analyses to run. The code below uses a fitted classifier, its training data `X_train` and `y_train`, and a query table named `customers`.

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

For training-row effects, automatic grids and background examples, use
the same data you supplied to fit.

```python
explainer = Explainer(model, context=(X_train, y_train))
```

If you fitted with counts, use
`Explainer(model, context=(X_train, y_train), sample_count=counts)`.
A removal drops all repetitions of the given original position.
Zero-count rows are excluded. Background sampling treats each active
row as one donor. When `max_context` sampled the fit, omit context.

The explainer copies the supplied data and reuses the full fit. Keep the
model and its settings unchanged. Create a new explainer after refitting.
Use unique feature names in training order and align Series indexes with
the training table. The explainer checks the feature count, available column
names and fitted classes. It cannot verify that the rows, targets or counts
are the originals.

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
rows with duplicate index labels. A focused row has a fresh analysis cache.

## Explore an input

```python
curve = one.feature_response("visits", [3, 5, 7, 9])
print(curve.values, curve.predictions, curve.changes)
print(curve.to_dataframe())

response = analysis.feature_response("visits", [3, 5, 7, 9])
print(response.individual)  # Individual conditional expectations
print(response.average)     # Partial dependence

surface = analysis.feature_response({"visits": [3, 7], "tickets": [1, 4]})
print(surface.average.unstack("tickets"))
```

The second example assumes `customers` has multiple rows. One row and one feature give a curve. Multiple rows or two features give
individual scores and their mean. Two axes form a Cartesian product.
If values are omitted, a single row uses up to nine observed training values
plus its current value. Multiple rows use up to nine observed query values.
A grid or scenario request defaults to 10,000 row-setting pairs.

## Compare specific changes

```python
offers = one.what_if(
    {"fewer tickets": {"tickets": 1}, "both": {"tickets": 1, "visits": 7}},
    validate_edit=lambda rows: rows.tickets.ge(0),
)
print(offers.original)
print(offers.predictions)
print(offers.changes)
```

A flat mapping such as `{"tickets": 1}` creates one scenario called
`edited`. For one row and one scenario, read `.prediction` and
`.change`. Use the plural tables above for multiple results.
Each scenario starts from the original input. Supply scalar
values in existing columns. A validation callback receives a copy of the
edited table in scope and returns an aligned boolean Series. All rows of
all scenarios must pass before scoring.

## Search for a target

```python
search = one.counterfactuals(
    target=0.4,
    direction="at_most",
    allowed_values={"visits": [5, 7, 9], "tickets": [1, 2]},
    max_evaluations=100,
)
print(search.candidates, search.n_evaluations, search.search_complete)
```

Use `at_least` for a lower bound. For inferred values, pass
`features=["visits", "tickets"]` instead of `allowed_values`. Check the
real-world feasibility of these values and their combinations before use.
The search tries fewer changed features first, then ranks matches by the
number of changes and normalized distance. It returns up to five candidates
by default. The 1,024-edit default budget counts cache hits. An empty
result only describes the evaluated grid. If the original already meets
the target, the first candidate has no changes.

## Explain the training context

```python
print(one.context_effects([0, 1, 2]).removals)
```

Each removal fits the remaining rows on a separate estimator. Changes are
relative to the full fit. The default checks the first eight training rows
in order. Check the `error` column for invalid subsets, such as a remaining
context with only one class. Subset fits can load a second copy of the model.
For attribution relative to a fixed reference, see [context Shapley](feature-shapley.md#context-shapley).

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
| `FeatureResponse` | `values`, `predictions`, `changes` | One per tested value |
| `PartialDependence` | `individual`, `average` | One per query with grid points as columns |
| `WhatIf` | `original`, `predictions`, `changes` | One per query and scenario |
| `ContextEffects` | `removals`, `changes` | One per removed row, including errors |
| `ContextContributions` | `contributions`, `reference_positions` | One per attributed row |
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
Row removals accumulate. Selecting another row creates an independent view.

JSON preserves duplicate labels using separate `index` and `data` arrays.
Tables add `columns` and `column_names`. Non-string mapping keys use an
array of key/value records. Missing and non-finite numbers become null.
Exports omit the model, training data, HTML and internal search trace.
Review query labels, edits and results before sharing.

Every input comparison holds the fit fixed. The row session reuses
matching input edits, feature attribution and prior removals. A new edit can
replay the entire original query batch to preserve its size and order.
Use `analysis.usage()` to see cumulative prediction calls, scored rows,
subset fits, cache hits for edits, attribution and removals, and elapsed
model time in seconds. Row views share these counters.
The browser changes only the view. Call Python again for new predictions.

The HTML contains displayed inputs, row labels, predictions and evaluated
edits. Display a public description of a removed row with
`one.dashboard(context_labels={0: "1 visit · 4 tickets"})`. Other rows
show only their position and score by default. Review these values before
sharing. Charts and tables run offline with JavaScript enabled. For a host that
renders scripts, use `one.dashboard().to_html(fragment=True)`.
