# Troubleshooting

Check what the model has already computed, then narrow the question to the input, class and row you want to inspect.

## Which calls run inference?

| Operation | Work |
| --- | --- |
| `analyze(X)` | One prediction call for the batch |
| `row()`, `estimate_cost()`, properties, exports and plots | No inference |
| Input edits and sweeps | Score new settings with the current fit |
| Feature attribution | Score masked inputs, often in batches |
| Global effects | Reuse row contributions and score missing queries or pair masks |
| Training row analyses | Verify supplied context once, then fit and score separate subsets |

An edit to one row can replay the full original batch to preserve its size and order. If your question concerns a single query, pass one row to `analyze()` from the start. A different batch can give a different score.

```python
before = analysis.usage()
analysis.feature_effects()
after = analysis.usage()
print(after["rows_scored"] - before["rows_scored"])
```

[usage()](reference/usage.md) is cumulative across row views. Reopening a row shares completed computations while keeping each view's exports separate. Use [estimate_cost()](reference/estimate-cost.md) to inspect work before a call.

## Why did replay fail?

Keep the fitted model and its settings unchanged. If the full masked score differs slightly from the recorded score, attribution checks the original query batch again. Larger or persistent mismatches raise an error. For a context replay error, check row order, targets, sample counts and model settings. If the fit used sampled data, omit context and supply an explicit feature reference or edit grid.

## Why do I need a row?

Local attribution, training-row removal and counterfactuals explain one query. With a batch, call `one = analysis.row(0)` first. Positions refer to the original input order, even if the DataFrame has duplicate index labels. Use [global_effects()](reference/global-effects.md) for a batch summary.

## Which probability am I seeing?

For one row the default is the predicted class. To compare churn risk across customers, call `explainer.analyze(customers, class_label="churn")`. Use a label from `analysis.probabilities.columns`. A change of `-0.1` is a drop of 10 percentage points.

## Why does a method need context?

The fitted model can score explicit input edits on its own. [Context sensitivity](reference/context-sensitivity.md) needs the original rows and targets to rebuild subsets. For single-row sweeps or searches without context, pass explicit `values` or `allowed_values`. See [how to supply training data](prediction-analysis.md#choose-the-fit).

## Why is my search empty?

Check `direction`, the target units, `n_rejected` and `search_complete`. Classification uses probabilities from 0 to 1 in Python. Enter 40% as `target=0.4`. The playground accepts percentages directly. A completed search covers only the combinations in your grid.

## Why is a dashboard missing a chart?

Call the method on the same view before building the dashboard. For example, run `one.feature_effects()` followed by `one.dashboard()`. Earlier snapshots stay unchanged. If your notebook blocks scripts, save the dashboard with [save_html()](reference/save-html.md) and open it in a browser.

## What is safe to share?

Check exported query labels, feature values, edits and scores. An HTML snapshot may include training-row descriptions you supply and evaluated alternatives beyond the displayed matches. Share only reviewed data. Use synthetic inputs or reviewed public datasets with source attribution.
