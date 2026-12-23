# Causilo Explainer

[![PyPI version](https://img.shields.io/pypi/v/causilo-explainer)](https://pypi.org/project/causilo-explainer/)
[![Tests](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml/badge.svg)](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml)
[![Code license: Apache 2.0](https://img.shields.io/badge/Code-Apache_2.0-blue)](#license)
![Experimental](https://img.shields.io/badge/status-experimental-orange)

**Why did [Causilo](https://github.com/nums-ai/causilo) make this prediction?**
See which features contributed, which training examples mattered, and how
the score changes when you edit the input.

> **Experimental.** The API may change. These explanations describe the model's
> behavior and do not establish real-world causal effects.

**[Try the playground](https://nums-ai.github.io/causilo-explainer/)** ·
[Regression example](https://nums-ai.github.io/causilo-explainer/regression.html) ·
[Quickstart](https://nums-ai.github.io/causilo-explainer/getting-started.html) ·
[API reference](https://nums-ai.github.io/causilo-explainer/api.html)

[![Interactive churn example showing feature and context effects, a response curve, scenarios and counterfactuals](https://raw.githubusercontent.com/nums-ai/causilo-explainer/main/docs/dashboard.png)](https://nums-ai.github.io/causilo-explainer/)

The demos use precomputed predictions on synthetic data. Select a feature,
try another value or filter counterfactuals by target. Download the HTML
to explore offline, or open **View Python** for the full example.

## Install

```sh
python -m pip install causilo-explainer
```

Use Python 3.10–3.14. This installs Causilo 1.5.1. The first fit downloads the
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

scenario = analysis.what_if({"visits": 7})
print(scenario.to_dataframe().round(4).to_string(index=False))
```

```text
 query scenario  original  prediction  change
     0   edited     0.615      0.4761 -0.1389
```

The predicted churn probability falls from **61.5% to 47.6%**, a drop of
13.9 percentage points. Only `visits` changed. All outputs below use
the same synthetic customer and Causilo 1.5.1 Light on CPU.

### Why was the original prediction 61.5%?

```python
effects = analysis.feature_effects()
print(effects.to_dataframe().round(4).to_string(index=False))
```

```text
feature  contribution  standard_error
 visits        0.0319          0.0006
tickets        0.3187          0.0006
```

Starting from a **26.4% baseline**, tickets contributed **+31.9 percentage
points** and visits **+3.2**. The contributions add up to the original
prediction minus the baseline.

## Ask the next question

<details>
<summary><strong>Does the score keep falling with more visits?</strong> · Feature response</summary>

```python
curve = analysis.feature_response("visits", [3, 5, 7, 9])
print(curve.to_dataframe().round(4).to_string(index=False))
```

```text
 value  prediction  change
     3      0.6150  0.0000
     5      0.6009 -0.0140
     7      0.4761 -0.1389
     9      0.6317  0.0167
```

At nine visits the score rises above the original prediction.

</details>

<details>
<summary><strong>Which training rows mattered?</strong> · Context effects</summary>

```python
removals = analysis.context_effects([0, 1, 2])
print(removals.to_dataframe().round(4).to_string(index=False))
```

```text
 context_position  prediction  change error
                0      0.3725 -0.2425  None
                1      0.6550  0.0400  None
                2      0.7535  0.1385  None
```

Removing training row 0 alone lowered the probability by 24.25 percentage
points. Each row is removed independently from the original training table.

</details>

<details>
<summary><strong>Which edits bring the score to 40% or less?</strong> · Counterfactuals</summary>

```python
search = analysis.counterfactuals(
    target=0.4, allowed_values={"visits": [5, 7, 9], "tickets": [1, 2]}, top_k=3
)
print(search.to_dataframe().round(4).to_string(index=False))
```

```text
                    changes  prediction  distance
             {'tickets': 2}      0.2388    0.6667
             {'tickets': 1}      0.1583    1.0000
{'visits': 5, 'tickets': 2}      0.2231    1.0000
```

The search prefers fewer changed features, then smaller normalized distances.

</details>

## Use the results

Read `effects.contributions` directly in Python. Use `effects.to_json()`
for one result or `analysis.to_dict()` for predictions and completed analyses.

<details>
<summary><strong>What does the JSON look like?</strong> · Feature effects</summary>

```json
{
  "prediction": 0.6149778366088867,
  "baseline": 0.264398983369271,
  "contributions": {
    "index": ["visits", "tickets"],
    "data": [0.031854754701877604, 0.318724098537738]
  },
  "standard_errors": {
    "index": ["visits", "tickets"],
    "data": [0.0005571055671937086, 0.000557105567193709]
  },
  "class_label": "churn"
}
```

</details>

In a notebook, display a result for its interactive view. Use `.plot()`
for one result or `.dashboard()` to combine completed analyses.

```python
effects.plot().save_html("effects.html")
analysis.dashboard().save_html("churn.html")
```

[Result types and JSON format](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html#use-the-result)

## What runs when?

Input edits and feature attribution run additional predictions on demand.
Training-row effects fit subsets on a separate estimator. Check
`analysis.usage()` for prediction calls, scored rows, subset fits and cache hits.

Keep the model unchanged during analysis. Supply the exact training rows
and targets used by `fit`. If you used `sample_count`, [pass it to the
explainer too](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html#choose-the-fit).

[Classification and dashboard](https://github.com/nums-ai/causilo-explainer/blob/main/examples/classification.py) ·
[Regression and row comparisons](https://github.com/nums-ai/causilo-explainer/blob/main/examples/regression.py) ·
[Static plot](https://github.com/nums-ai/causilo-explainer/blob/main/examples/plot.py) ·
[Analysis guide](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html) ·
[Shapley details](https://nums-ai.github.io/causilo-explainer/feature-shapley.html) ·
[Contributing](https://github.com/nums-ai/causilo-explainer/blob/main/CONTRIBUTING.md)

## License

Causilo Explainer code is licensed under [Apache-2.0](https://github.com/nums-ai/causilo-explainer/blob/main/LICENSE).
Causilo 1.5 model weights are licensed separately under the
[Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE).
