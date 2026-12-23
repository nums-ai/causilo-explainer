# Quickstart

How does the model’s churn prediction change with more visits? Try a different visit count, then reproduce the prediction in Python.

## Install

Use Python 3.10–3.14. Installing [Causilo Explainer](https://pypi.org/project/causilo-explainer/) also installs Causilo 1.5.1. The first fit downloads the [model checkpoint](https://huggingface.co/nums-ai/causilo-1.5).

```sh
python -m pip install causilo-explainer
```

These docs follow the repository. For features newer than the PyPI release, run `python -m pip install .` in a checkout of [Causilo Explainer](https://github.com/nums-ai/causilo-explainer).

Already have a fitted model? Skip the fit and use [your own data](prediction-analysis.md#choose-the-fit).

## Fit the example model

Start with a synthetic customer who made **3 visits** and opened **4 tickets**. The classifier predicts whether the customer will leave.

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
```

## Get a prediction

Pick the class you want to explain. [analyze()](reference/analyze.md) makes one model call. You can skip a separate call to `predict()`.

```python
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(customer, class_label="churn")
print(f"{analysis.prediction:.2%}")
```

```text
61.50%
```

The score is the predicted probability of churn. The optional `context` lets you use training examples as a baseline and [measure their influence](reference/context-sensitivity.md). For simple input edits, `Explainer(model)` is enough.

## Change one input

Keep tickets at four and change visits from three to seven. [what_if()](reference/what-if.md) scores the edited row with the same fitted model.

```python
edit = analysis.what_if({"visits": 7})
print(f"{edit.prediction:.2%} ({edit.change * 100:+.2f} pp)")
```

```text
47.61% (-13.89 pp)
```

The predicted probability dropped by **13.89 percentage points**. This describes how the model responds to an edit. It cannot tell you whether increasing visits would prevent churn.

## Explain the original score

[feature_effects()](reference/feature-effects.md) attributes the original score to the inputs. Your earlier edit left that prediction intact.

```python
effects = analysis.feature_effects()
print(f"Baseline {effects.baseline:.2%}")
for name, value in effects.contributions.items():
    print(f"{name} {value * 100:+.2f} pp")
```

```text
Baseline 26.44%
visits +3.19 pp
tickets +31.87 pp
```

Starting at 26.44%, the two contributions add up to 61.50%. Tickets explain most of the difference. See [how Shapley values work](feature-shapley.md).

## Save the result

```python
analysis.feature_response("visits", [3, 5, 7, 9])
analysis.dashboard().save_html("churn.html")
```

Open `churn.html` locally to explore the computed results. The [playground](https://nums-ai.github.io/causilo-explainer/index.html) also includes training rows and a search for alternatives. For a numeric target, try [predicting daily rentals](regression-guide.md).
