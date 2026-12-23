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

## Start with a fitted model

```python
from causilo_explainer import Explainer

analysis = Explainer(model).analyze(X_test)
print(analysis.predictions)
first = analysis.row(0)
print(first.feature_effects().contributions)
```

`analyze()` calls the fitted model once. You can skip a separate `predict()`.
For classification, `analysis.probabilities` contains every class and
`.row(0)` defaults to the predicted class. Regression returns means.

Pass `context=(X_train, y_train)` when you want to inspect training rows,
infer feature values or use training examples as a Shapley background.
The explainer copies this table and reuses the fitted model.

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

model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(customer, class_label="churn")

print(f"Original: {analysis.prediction:.1%}")
scenario = analysis.what_if({"visits": 7})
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

## Use the results

Read the data directly in Python. Export a table or JSON for other tools.

```python
effects = analysis.feature_effects()
print(effects.contributions)
print(effects.to_dataframe())
print(effects.to_json(indent=2))

removals = analysis.context_effects([0, 1, 2])
print(removals.changes)
snapshot = analysis.to_dict()  # Predictions and completed analyses
```

In a notebook, display a result for its interactive view. Use `.plot()`
for one result or `.dashboard()` to combine completed analyses.

```python
effects.plot().save_html("effects.html")
analysis.dashboard().save_html("churn.html")
```

[Result types and JSON format](docs/prediction-analysis.md#use-the-result)

## What runs when?

Input edits and feature attribution run additional predictions on demand.
Training-row effects fit subsets on a separate estimator. Check
`analysis.usage()` for prediction calls, scored rows, subset fits and cache hits.

Keep the model unchanged during analysis. Supply the exact training rows
and targets used by `fit`. If you used `sample_count`, [pass it to the
explainer too](docs/prediction-analysis.md#choose-the-fit).

[Classification and dashboard](examples/classification.py) ·
[Regression and row comparisons](examples/regression.py) ·
[Static plot](examples/plot.py) · [Analysis guide](docs/prediction-analysis.md) ·
[Shapley details](docs/feature-shapley.md) · [Contributing](CONTRIBUTING.md)
