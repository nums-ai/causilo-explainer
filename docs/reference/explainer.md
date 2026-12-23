# Explainer

Wrap a fitted Causilo classifier or regressor. Keep the model unchanged while you explore its predictions.

## Parameters

- `model` `CausiloClassifier | CausiloRegressor` A fitted estimator. A new fit on this object requires a new explainer.
- `X_train` `DataFrame` Legacy positional training features. Pass with `y_train` to fit a separate estimator. Omit both to reuse the fitted model.
- `y_train` `Series | ndarray` Targets for the positional training form. Supply one value per training row.
- `context` `tuple[DataFrame, Series | ndarray]` The exact features and targets used for fitting. Enables training-row effects, inferred values and background sampling. The explainer copies these data. Omit if `max_context` sampled the fit.
- `sample_count` `Series | ndarray` Original nonnegative integer counts from fitting. Zero-count rows are excluded. Pass with training data and align Series indexes with the table.

## Returns

`Explainer` ready for [analyze()](analyze.md). Wrapping a fitted model makes no predictions.

## Training data

Choose one form. Use `Explainer(model)` for explicit edits, or add `context=(X, y)` to inspect training examples. Combining context with positional training data raises `ValueError`. The explainer can check the schema and classes, but cannot verify the original row identities.

## Example

```python
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(customer)
print(analysis.predictions.iloc[0])
```

```text
churn
```
