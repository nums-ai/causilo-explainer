# Regression

Compare predictions across a batch, then focus on one row. Here the model predicts daily bike rentals from temperature and rain.

## Fit a regressor

The synthetic data uses degrees Celsius and a rain indicator. A value of `1` means rain.

```python
import pandas as pd
from causilo import CausiloRegressor
from causilo_explainer import Explainer

weather = pd.DataFrame({
    "temperature": [8, 10, 12, 15, 16, 18, 20, 22, 23, 27, 28, 30],
    "rain": [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0],
})
rentals = pd.Series([15, 9, 24, 30, 19, 22, 40, 44, 29, 52, 33, 58])
days = pd.DataFrame(
    {"temperature": [18, 24], "rain": [0, 1]}, index=["Mon", "Tue"]
)
model = CausiloRegressor(mode="light", device="cpu").fit(weather, rentals)
```

## Predict two days

Regression returns a mean for each row. Omit `class_label` and read scores in the units of the target.

```python
batch = Explainer(model).analyze(days)
print(batch.predictions.round(2).to_dict())
```

```text
{'Mon': 36.18, 'Tue': 29.91}
```

## Compare temperatures

Sweep three temperatures while keeping each day's original rain value. The average across days is a [partial dependence](reference/feature-response.md) curve. Use `response.individual` to see each day separately.

```python
response = batch.feature_response("temperature", [15, 20, 25])
print(response.average.round(2).to_dict())
```

```text
{15: 23.71, 20: 32.51, 25: 39.95}
```

## Focus on Tuesday

Select the second row using its zero-based position. [row()](reference/row.md) reuses the prediction. Each row view starts with its own empty analysis history.

```python
day = batch.row(1)
dry = day.what_if({"rain": 0})
print(f"{day.prediction:.2f} to {dry.prediction:.2f} ({dry.change:+.2f})")
```

```text
29.91 to 47.25 (+17.34)
```

At 24°C, switching to a dry day adds about 17 predicted rentals. Compare this with a warmer day in the [regression playground](https://nums-ai.github.io/causilo-explainer/regression.html).

## Find a target

Use `at_least` to look for predictions of 45 rentals or more. The allowed values define a finite set of weather scenarios.

```python
matches = day.counterfactuals(
    target=45,
    direction="at_least",
    allowed_values={"rain": [0], "temperature": [18, 21, 27, 30]},
)
print(matches.to_dataframe())
```

Check `matches.search_complete` before interpreting an empty table. See [counterfactuals()](reference/counterfactuals.md) for search limits and ranking.
