# Getting started

Explain a classification or regression prediction using a fitted Causilo
model. Start with the [interactive demo](index.html) to try the controls
without installing anything.

## Install

Use Python 3.10–3.14. The package installs Causilo 1.5.1. The first fit
downloads the public checkpoint for your task.

```sh
python -m pip install git+https://github.com/nums-ai/causilo-explainer.git
```

## Explain a customer prediction

This synthetic classifier uses two inputs. The customer visited three times
and opened four support tickets.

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
analysis = Explainer(model, context=(X, y)).analyze(customer, class_label="churn")
print(analysis.prediction)
```

The original score is about **61.5%**. The optional context supplies the
training examples for background values and row removals.

## Explore a change

```python
effects = analysis.feature_effects()
print(effects.to_dataframe())
analysis.context_effects([0, 1, 2])
analysis.feature_response("visits", [3, 5, 7, 9])
analysis.feature_response("tickets", [1, 2, 3, 4, 5])
scenario = analysis.what_if({"visits": 7})
print(scenario.prediction)
```

Seven visits gives about **47.6%** with tickets held fixed. In the demo,
select **tickets** to switch curves. Each point is an evaluated input.

## Find alternatives

```python
matches = analysis.counterfactuals(
    target=0.4,
    allowed_values={"visits": [5, 7, 9], "tickets": [1, 2]},
)
print(matches.to_dataframe())
analysis.dashboard().save_html("churn.html")
```

Open the file locally. Lowering the target in the browser filters the
evaluated candidates. To explore new inputs, run Python again.
The results describe model behavior and do not establish causality.

## Try regression

The [rental demo](regression.html) predicts a numeric value. A dry day
changes the prediction from about 29.9 to 47.3 for the selected query.

```python
from causilo import CausiloRegressor

weather = pd.DataFrame({
    "temperature": [8, 10, 12, 15, 16, 18, 20, 22, 23, 27, 28, 30],
    "rain": [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0],
})
rentals = pd.Series([15, 9, 24, 30, 19, 22, 40, 44, 29, 52, 33, 58])
days = pd.DataFrame({"temperature": [18, 24], "rain": [0, 1]})
model = CausiloRegressor(mode="light", device="cpu").fit(weather, rentals)
day = Explainer(model).analyze(days).row(1)
print(day.what_if({"rain": 0}).to_dataframe())
```

Continue with the [analysis guide](prediction-analysis.md) or
[Shapley attribution](feature-shapley.md).
