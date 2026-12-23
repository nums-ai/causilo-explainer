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

**[Try the playground](https://nums-ai.github.io/causilo-explainer/)** ·
[Quickstart](https://nums-ai.github.io/causilo-explainer/getting-started.html) ·
[API reference](https://nums-ai.github.io/causilo-explainer/api.html)

## Would a contract change this customer's churn score?

For one prepaid customer, Causilo predicts **50.41%** churn probability.
Changing only the tariff plan to a contract raises the score to **57.59%**.
Which inputs explain the original score? What if calls failed more often?

[![Guided telecom conversation with a churn prediction and ranked feature contributions](https://raw.githubusercontent.com/nums-ai/causilo-explainer/main/docs/dashboard.png)](https://nums-ai.github.io/causilo-explainer/index.html#feature-effects)

Choose a follow-up question to see a saved model result. Explore the chart,
open **View Python** to reproduce it or download the full dashboard.
The playground works without a server-side model or a chat API.

| Dataset | Rows × features | Try asking |
| --- | ---: | --- |
| [Telecom churn](https://nums-ai.github.io/causilo-explainer/) | 3,150 × 13 | [What if they switched plans?](https://nums-ai.github.io/causilo-explainer/index.html#what-if) |
| [Auto MPG](https://nums-ai.github.io/causilo-explainer/small.html) | 398 × 7 | [Does one training car move the estimate?](https://nums-ai.github.io/causilo-explainer/small.html#context-sensitivity) |
| [Credit default](https://nums-ai.github.io/causilo-explainer/tall.html) | 30,000 × 23 | [Do the same features matter in both groups?](https://nums-ai.github.io/causilo-explainer/tall.html#compare-groups) |
| [Gasoline spectra](https://nums-ai.github.io/causilo-explainer/wide.html) | 60 × 401 | [Which wavelengths contribute most?](https://nums-ai.github.io/causilo-explainer/wide.html#feature-effects) |

[Data sources, held-out scores and measured costs](https://nums-ai.github.io/causilo-explainer/real-tables.html)

## Install

```sh
python -m pip install causilo-explainer
```

Use Python 3.10–3.14. The first fit downloads a [Causilo checkpoint](https://huggingface.co/nums-ai/causilo-1.5).
With your own fitted model, start here.

```python
from causilo_explainer import Explainer

batch = Explainer(model).analyze(X_test)
print(batch.predictions)
print(batch.row(0).feature_effects().contributions)
```

## Reproduce the telecom conversation

This README follows main. Run from the repository root to use the
[example loader](https://github.com/nums-ai/causilo-explainer/blob/main/examples/real_tables.py).
It downloads and verifies the public Iranian Churn dataset.

```sh
git clone https://github.com/nums-ai/causilo-explainer.git
cd causilo-explainer
python -m pip install .
```

```python
from causilo import CausiloClassifier
from causilo_explainer import Explainer
from examples.real_tables import load_case, sampling

X, y, customer = load_case("standard")
model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(
    customer, class_label="churn", shapley=sampling(X, "standard")
)

contract = analysis.what_if({"Tariff Plan": 2})
print(f"Prepaid  {analysis.prediction:.2%}")
print(f"Contract {contract.prediction:.2%} ({contract.change * 100:+.2f} pp)")
```

```text
Prepaid  50.41%
Contract 57.59% (+7.18 pp)
```

The example uses a held-out customer near the 50% mark in the original CPU
run. A scenario measures how the model responds to an edit. It cannot show
whether offering a contract would cause this customer to leave.

```python
effects = analysis.feature_effects()
values = effects.contributions
for name in values.abs().nlargest(3).index:
    print(f"{name} {values[name] * 100:+.2f} pp")
```

```text
Status +18.17 pp
Call Failure -16.99 pp
Frequency of use +10.39 pp
```

All 13 signed contributions add to the **25.02%** reference score to recover
the original prediction. The example uses four training rows as a reference
and samples 16 feature orders. Scores can vary by device and library version.

## Work with the results

```python
print(effects.to_dataframe())
print(analysis.usage())
analysis.feature_response("Call Failure", [0, 2, 5, 10, 15])
analysis.dashboard().save_html("churn.html")
```

`analyze()` predicts once. Each additional analysis runs when requested.
Use `estimate_cost()` before expensive calls. Pass the original training
data as `context` for sensitivity checks. Keep the model unchanged throughout
the analysis. Review displayed inputs before sharing any HTML or JSON.

[Compare groups](https://nums-ai.github.io/causilo-explainer/api-global-effects.html) ·
[Find edits that meet a target](https://nums-ai.github.io/causilo-explainer/api-counterfactuals.html) ·
[Result formats](https://nums-ai.github.io/causilo-explainer/prediction-analysis.html#use-the-result) ·
[Static plot](https://github.com/nums-ai/causilo-explainer/blob/main/examples/plot.py) ·
[Contributing](https://github.com/nums-ai/causilo-explainer/blob/main/CONTRIBUTING.md)

## License

Causilo Explainer code is licensed under [Apache-2.0](https://github.com/nums-ai/causilo-explainer/blob/main/LICENSE).
Causilo 1.5 model weights are licensed separately under the
[Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE).
