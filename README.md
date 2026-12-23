# Causilo Explainer

[![PyPI version](https://img.shields.io/pypi/v/causilo-explainer)](https://pypi.org/project/causilo-explainer/)
[![Tests](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml/badge.svg)](https://github.com/nums-ai/causilo-explainer/actions/workflows/tests.yml)
[![Code license: Apache 2.0](https://img.shields.io/badge/Code-Apache_2.0-blue)](#license)
![Experimental](https://img.shields.io/badge/status-experimental-orange)

**Why did [Causilo](https://github.com/nums-ai/causilo) make this prediction?**
See which features contributed, compare groups of predictions, inspect
training examples and find input changes that meet a target.

> **Experimental.** The API may change. These explanations describe the model's
> behavior and do not establish real-world causal effects.

**[Explore real datasets](https://nums-ai.github.io/causilo-explainer/real-tables.html)** ·
[Quickstart](https://nums-ai.github.io/causilo-explainer/getting-started.html) ·
[API reference](https://nums-ai.github.io/causilo-explainer/api.html)

## Choose a table

Open an interactive analysis from a real model run. Each page includes the
Python example and an offline HTML download.

| Table | Rows × features | Explore | Held-out score |
| --- | ---: | --- | ---: |
| [Small · Auto MPG](https://nums-ai.github.io/causilo-explainer/small.html) | 398 × 7 | Remove a training car and check the prediction | MAE 1.47 MPG |
| [Standard · Telecom](https://nums-ai.github.io/causilo-explainer/standard.html) | 3,150 × 13 | Compare two plans for one customer | ROC AUC 0.999 |
| [Tall · Credit](https://nums-ai.github.io/causilo-explainer/tall.html) | 30,000 × 23 | Compare contributions across repayment groups | ROC AUC 0.794 |
| [Wide · Gasoline](https://nums-ai.github.io/causilo-explainer/wide.html) | 60 × 401 | Inspect wavelengths behind an octane estimate | MAE 0.247 |

Scores describe predictions on one split. Explanations cover one test row per
table or 16 sampled accounts for Credit. See [data sources, limitations and
measured costs](https://nums-ai.github.io/causilo-explainer/real-tables.html) or run the [example](https://github.com/nums-ai/causilo-explainer/blob/main/examples/real_tables.py).

[![Auto MPG dashboard with feature contributions and training-row sensitivity](https://raw.githubusercontent.com/nums-ai/causilo-explainer/main/docs/dashboard.png)](https://nums-ai.github.io/causilo-explainer/small.html)

For a short synthetic example, try [classification](https://nums-ai.github.io/causilo-explainer/),
[regression](https://nums-ai.github.io/causilo-explainer/regression.html) or
[group comparisons](https://nums-ai.github.io/causilo-explainer/segments.html).

## Install

```sh
python -m pip install causilo-explainer
```

Use Python 3.10–3.14. This installs Causilo 1.5.1. The first fit downloads the
[checkpoint for your task](https://huggingface.co/nums-ai/causilo-1.5).

This README follows the repository. To use features newer than the PyPI
release, run `python -m pip install .` from a checkout of this branch.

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

To explain a prediction against a specific example or cohort, use
`Explainer(model, reference=peers, reference_name="New customers")`.
The reference needs the input columns only. Read `effects.reference` to
see what the comparison used.

## Ask the next question

<details>
<summary><strong>Which features matter across customers?</strong> · Global effects</summary>

```python
customers = pd.DataFrame({
    "visits": [3, 7, 9, 13, 20, 5],
    "tickets": [4, 2, 1, 1, 0, 2],
})
batch = explainer.analyze(customers, class_label="churn")
report = batch.global_effects(
    groupby=customers.visits.gt(7),
    quality="balanced",
    interactions=[("visits", "tickets")],
)
for row in report.summary.itertuples():
    print(f"{row.feature} {row.mean_abs_contribution * 100:.2f} pp")
```

```text
tickets 12.95 pp
visits 3.82 pp
```

These are **mean absolute** contributions across six predictions.
Compare `report.by_group`, inspect `report.distribution("tickets")` or
open `report.plot()` to switch between groups and pair interactions.
By default, larger batches sample up to 32 queries.

</details>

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
<summary><strong>Could one training example change the decision?</strong> · Context sensitivity</summary>

```python
check = analysis.context_sensitivity([0, 1, 2], threshold=0.5)
low, high = check.prediction_range
print(f"{low:.2%} to {high:.2%}")
print(f"Largest shift {check.max_abs_change * 100:.2f} pp")
print(f"Crossings {check.threshold_crossings}")
```

```text
37.25% to 75.35%
Largest shift 24.25 pp
Crossings 1
```

The original churn score was **61.50%**. Removing row 0 lowered it to
**37.25%**, crossing the 50% cutoff. The other two removals kept it above
the cutoff. This checks three of twelve training rows. It measures sensitivity
to the training data and cannot establish prediction accuracy.

Call `analysis.context_sensitivity()` to check up to 32 rows or pass
`top_k=5` to search for large shifts. Inspect `check.removals` to see
individual scores and errors.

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

The default ranking prefers fewer changes, then smaller normalized distances.
Use `constraints` for ranges, steps and costs. The callback can rule out
infeasible combinations before scoring.

```python
options = analysis.counterfactuals(
    target=0.4,
    constraints={
        "tickets": {"min": 1, "max": 4, "step": 1, "cost": 3},
        "visits": {"min": 3, "max": 11, "step": 2},
    },
    validate_edit=lambda rows: rows.visits.add(rows.tickets).le(12),
    diverse=True,
)
print(options.n_evaluations, options.n_rejected)  # 15 4
```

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
  "class_label": "churn",
  "reference": {
    "kind": "training",
    "label": "Training rows",
    "size": 12,
    "population_size": 12,
    "sampling_seed": 0
  },
  "estimator": "permutation",
  "n_evaluations": 37,
  "n_permutations": 128,
  "random_state": 0,
  "quality": null,
  "stopped_early": false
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
Preview costs and cap the number of additional rows before running a method.

```python
print(analysis.estimate_cost("feature_effects", quality="balanced"))
result = analysis.feature_effects(quality="balanced", max_scored_rows=100)
print(result.estimator, analysis.usage())
```

`fast`, `balanced` and `high` use paired orders and stop on stable
estimates, or use exact enumeration when cheaper. Omit `quality` for the
original estimator. Views of a query share cached work for matching settings.
Training-row analyses first check the supplied context by replaying the
full fit on a separate estimator. Agreement cannot prove row identity.

Keep the model unchanged during analysis. Supply the exact training rows
and targets used by `fit`. If you used `sample_count`, [pass it to the
explainer too](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html#choose-the-fit).

[Classification and dashboard](https://github.com/nums-ai/causilo-explainer/blob/main/examples/classification.py) ·
[Groups and constraints](https://github.com/nums-ai/causilo-explainer/blob/main/examples/segments.py) ·
[Regression and row comparisons](https://github.com/nums-ai/causilo-explainer/blob/main/examples/regression.py) ·
[Static plot](https://github.com/nums-ai/causilo-explainer/blob/main/examples/plot.py) ·
[Analysis guide](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html) ·
[Shapley details](https://nums-ai.github.io/causilo-explainer/feature-shapley.html) ·
[Contributing](https://github.com/nums-ai/causilo-explainer/blob/main/CONTRIBUTING.md)

## License

Causilo Explainer code is licensed under [Apache-2.0](https://github.com/nums-ai/causilo-explainer/blob/main/LICENSE).
Causilo 1.5 model weights are licensed separately under the
[Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE).
