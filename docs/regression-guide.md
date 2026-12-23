# Explain fuel economy

How much would the predicted fuel economy change if a car weighed less? Explore [Auto MPG](small.html) or use the [quickstart installation](getting-started.md#install) to reproduce the analysis from the repository root.

## Fit a regressor

```python
from causilo import CausiloRegressor
from causilo_explainer import Explainer
from examples.real_tables import load_case, sampling

X, y, car = load_case("small")
model = CausiloRegressor(mode="light", device="cpu").fit(X, y)
```

## Predict the first test car

```python
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(car, shapley=sampling(X, "small"))
```

```python
print(f"{analysis.prediction:.2f} MPG")
```

```text
15.30 MPG
```

Regression scores and contributions use the target unit. This car weighs 3,693 lb. The [training data](real-tables.md#small) contains 318 other cars.

## Explore weight

```python
weights = [2000, 2500, 3000, 3500, 4000]
curve = analysis.feature_response("Weight", weights)
print(curve.to_dataframe())
matches = analysis.counterfactuals(
    target=16, direction="at_least", allowed_values={"Weight": weights}
)
print(matches.candidates)
```

Only 2,000 lb clears 16 MPG on this grid. This model comparison holds engine size and every other input fixed. A real redesign could change several inputs at once.

## Check the training examples

```python
check = analysis.context_sensitivity(max_evaluations=12, random_state=42)
print(f"Largest shift {check.max_abs_change:.3f} MPG")
analysis.feature_effects()
analysis.dashboard().save_html("auto-mpg.html")
```

```text
Largest shift 0.071 MPG
```

Each check removes a single training car and fits a separate model. The result covers the 12 checked cars only. [Inspect individual removals](small.html#context-sensitivity).
