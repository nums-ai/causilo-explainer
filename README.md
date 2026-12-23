# Causilo Explainer

[![Tests](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml/badge.svg)](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml)
![Experimental](https://img.shields.io/badge/status-experimental-orange)

**Why did [Causilo](https://github.com/nums-ai/causilo) make this prediction?**
See which features contributed, which training examples mattered, and how
the score changes when you edit the input.

> [!WARNING]
> Experimental. The API may change. These explanations describe the model's
> behavior and do not establish real-world causal effects.

## Install

```sh
python -m pip install git+https://github.com/nums-ai/causilo-explainer.git
```

Python 3.10–3.14. Includes Causilo 1.5.1. The first fit downloads the
[checkpoint for your task](https://huggingface.co/nums-ai/causilo-1.5).

## Explain one prediction

Try it on a small synthetic customer table. What happens to predicted
churn if this customer visits seven times instead of three?

```python
import pandas as pd
from causilo import CausiloClassifier
from causilo_explainer import Explainer

X = pd.DataFrame({
    "visits":  [1, 2, 4, 7, 9, 11, 14, 17, 20, 9, 10, 2],
    "tickets": [4, 1, 3, 3, 2,  2,  1,  1,  0, 5,  1, 1],
})
y = (2 * X.tickets > X.visits).map({True: "churn", False: "stay"})
customer = pd.DataFrame({"visits": [3], "tickets": [4]})

model = CausiloClassifier(mode="light", device="cpu")
explainer = Explainer(model, X, y)
analysis = explainer.explain(customer, class_label="churn")

print(f"Original: {analysis.prediction:.1%}")
scenario = analysis.what_if({"visits": 7}).result
print(f"Edited:   {scenario.prediction:.1%}")
```

With Causilo 1.5.1 on CPU, the example gave **61.5% → 47.6%**.
The number of tickets and the fitted context stayed the same.

## Ask the next question

| Question | Call |
| --- | --- |
| Which features contributed? | `analysis.feature_effects()` |
| Which training rows mattered? | `analysis.context_effects([0, 1, 2])` |
| How does the score vary with visits? | `analysis.feature_response("visits", [3, 5, 7, 9])` |
| What if two inputs change together? | `analysis.what_if({"visits": 7, "tickets": 1})` |
| Which edits bring the probability down to 40% or less? | `analysis.counterfactuals(target=0.4, features=["visits", "tickets"])` |

Run a call in a notebook for its interactive view. Use `.result` for Python data.
The dashboard combines completed analyses without running the model again.

```python
print(analysis.feature_effects().result.contributions)
print(analysis.context_effects([0, 1, 2]).result.removals)
analysis.dashboard().save_html("churn.html")
```

## Predict and analyze with one fit

With the Causilo source build that provides `predict_with_analysis`, reuse the
training table from `fit`. The PyPI release 1.5.1 still uses `Explainer` above.

```python
model.fit(X, y, retain_for_analysis=True)
analysis = model.predict_with_analysis(customer, class_label="churn")
print(analysis.predictions, analysis.probabilities)
print(analysis.usage())  # One prediction call, zero subset fits

print(analysis.what_if({"visits": 7}).result.change)
print(analysis.context_effects([0]).result.removals)
```

Only the requested analyses run. Retention keeps a separate in-memory copy
of active training rows and targets. Skip it for explicit input edits alone.
See [retention and costs](docs/prediction-analysis.md#predict-with-analysis).

## Already fitted a model?

```python
analysis = Explainer(fitted_regressor).explain(X_test)
print(analysis.scores)
response = analysis.feature_response("temperature", [15, 20, 25]).result
print(response.average)       # Mean across rows
print(response.individual)    # One response per row
print(analysis.row(0).feature_effects().result.contributions)
```

- `Explainer(fitted_model)` reuses the fit. Keep the model unchanged.
  Without retention, provide explicit values for single-row sweeps and searches.
- `Explainer(model, X_train, y_train)` fits a private copy with the same
  settings. This enables training-row explanations and inferred grids.
- For multiple classification rows, pass `class_label` to compare the same
  probability across rows. Use `.row(0)` to focus on the first prediction.

[Classification and dashboard](examples/classification.py) ·
[Regression and row comparisons](examples/regression.py) ·
[Static plot](examples/plot.py) · [Analysis guide](docs/prediction-analysis.md) ·
[Shapley details](docs/feature-shapley.md) · [Contributing](CONTRIBUTING.md)
