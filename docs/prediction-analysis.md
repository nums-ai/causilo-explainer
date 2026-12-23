# Prediction analysis

## Predict with analysis

In a Causilo build with the estimator integration, call
`model.fit(X_train, y_train, retain_for_analysis=True)` once. Then use
`analysis = model.predict_with_analysis(X_test)`. The result exposes
`.predictions` and `.probabilities` (None for regression). For classification,
use `.row(0)` for the predicted class or `.row(0, class_label="churn")`
for a specific probability. Pass a shared `class_label` at prediction time
for multi-row score comparisons.

`analysis.usage()` counts successful prediction calls, rows scored (including
replayed batches), subset fits, and cache hits for edits, feature attribution
and individual row removals. Model time is measured in seconds. Row views
share these counters. Selecting a row never runs inference.

Retention is off by default. With retention, active rows supply feature grids
and background examples. A context removal drops all copies of that original
zero-based position. Subset fits use the original counts and fit settings.
Zero-count positions are unavailable. If `max_context` triggers sampling,
there is no shared table for row effects or inferred training grids.
Without a shared table you can still edit inputs, supply grids and compute
feature effects with missing-value masking.

Existing sessions can keep training data alive. Release them when finished.
After another fit, saved scores remain readable but new inference requires
a new session. Loading a saved estimator does not restore the analysis copy.

## Choose the fit

Pass a `CausiloClassifier` or `CausiloRegressor`. Use a nonempty pandas
DataFrame with unique column names. A target Series must match the training
index, including row order. You can also pass a one-dimensional array.
The explainer copies the tables and aligns query columns to the fitted schema.

| Start with | Behavior |
| --- | --- |
| `Explainer(model, X_train, y_train)` | Fit a new estimator from the model's constructor settings. Keep the training rows for background values and subset fits. |
| `Explainer(fitted_model)` | Reuse the existing single-table fit. Keep it unchanged until you finish. Use the analysis context if retained. |

Supplying a training table always creates a fresh fit. Fit-time arguments
such as sample counts are not copied. For a sampled or weighted fit, use
the fitted estimator directly to explain its existing predictions. When
supplying training data, keep the number of rows within `max_context`
so a training-row explanation can identify the actual rows.

## Select a score

```python
analysis = explainer.explain(customers, class_label="churn")
print(analysis.scores)
one = analysis.row(0)
print(one.prediction)
```

Classification uses probabilities in the fitted model's class order.
A single row defaults to its predicted class. For multiple rows, supply a
shared label or select one position with `query_position=0`. Regression
uses the model's mean prediction. Positions are zero-based and distinguish
rows with duplicate index labels. A focused row has a fresh analysis cache.

## Explore an input

```python
curve = one.feature_response("visits", [3, 5, 7, 9]).result
print(curve[["value", "prediction", "change"]])

response = analysis.feature_response("visits", [3, 5, 7, 9]).result
print(response.individual)  # Individual conditional expectations
print(response.average)     # Partial dependence

surface = analysis.feature_response({"visits": [3, 7], "tickets": [1, 4]}).result
print(surface.average.unstack("tickets"))
```

One row and one feature give a curve. Multiple rows or two features give
individual scores and their mean. Two axes form a Cartesian product.
If values are omitted, a single row uses up to nine observed training values
plus its current value. Multiple rows use up to nine observed query values.
A grid or scenario request defaults to 10,000 row-setting pairs.

## Compare specific changes

```python
offers = one.what_if(
    {"fewer tickets": {"tickets": 1}, "both": {"tickets": 1, "visits": 7}},
    validate_edit=lambda rows: rows.tickets.ge(0),
).result
print(offers.original)
print(offers.predictions)
print(offers.changes)
```

A flat mapping such as `{"tickets": 1}` creates one scenario called
`edited`. For one row and one scenario, read `.result.prediction` and
`.result.change`. Use the plural tables above for multiple results.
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
).result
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
print(one.context_effects([0, 1, 2]).result.removals)
```

Each removal fits the remaining rows on a separate estimator. Changes are
relative to the full fit. The default checks the first eight training rows
in order. Check the `error` column for invalid subsets, such as a remaining
context with only one class. Subset fits can load a second copy of the model.
For attribution relative to a fixed reference, see [context Shapley](feature-shapley.md#context-shapley).

## Share a snapshot

```python
one.dashboard().save_html("analysis.html")
```

Every input comparison holds the fit fixed. The row session reuses
matching input edits, feature attribution and prior removals. A new edit can
replay the entire original query batch to preserve its size and order.
The browser changes only the view. Call Python again for new predictions.

The HTML contains displayed inputs, row labels, predictions and evaluated
edits. Review these values before sharing. Charts load Observable Plot from
a remote host. Multi-row comparison tables work offline. For a host that
renders scripts, use `one.dashboard().to_html(fragment=True)`.
