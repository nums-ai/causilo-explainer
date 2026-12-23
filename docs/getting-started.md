# Explain a churn prediction

A telecom customer on prepaid service has a predicted churn probability of **50.41%**. What would the model say if the same customer had a contract? [Try the guided conversation](index.html) or reproduce it below.

## Install

Install [Causilo Explainer](https://pypi.org/project/causilo-explainer/) with `python -m pip install causilo-explainer` for your own model. These docs track main. To run the examples, use Python 3.10–3.14 and run Python from the repository root so it can import the example loader.

```sh
git clone https://github.com/nums-ai/causilo-explainer.git
cd causilo-explainer
python -m pip install .
```

The first run downloads the public [Iranian Churn dataset](real-tables.md#standard) and a [Causilo checkpoint](https://huggingface.co/nums-ai/causilo-1.5). Scores may vary slightly by device and package version.

## Fit the model

`load_case` returns training inputs, labels and one held-out customer. We chose the test row closest to 50% in the original CPU run and fixed its position. This makes a borderline case easy to inspect.

```python
from causilo import CausiloClassifier
from causilo_explainer import Explainer
from examples.real_tables import load_case, sampling

X, y, customer = load_case("standard")
model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
```

## Select a score

```python
explainer = Explainer(model, context=(X, y))
analysis = explainer.analyze(
    customer, class_label="churn", shapley=sampling(X, "standard")
)
```

```python
print(f"{analysis.prediction:.2%}")
```

```text
50.41%
```

[analyze()](reference/analyze.md) predicts once. The sampling settings specify four training examples and 16 permutation orders for later attribution. No contributions have been calculated yet.

## Compare plans

```python
contract = analysis.what_if({"Tariff Plan": 2})
print(f"{contract.prediction:.2%} ({contract.change * 100:+.2f} pp)")
```

```text
57.59% (+7.18 pp)
```

Plan 1 is prepaid and plan 2 is a contract. All other inputs stay fixed. This difference describes the model. It cannot tell us whether offering a contract causes churn.

## Inspect the main contributions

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

These are three of thirteen contributions. Together, all thirteen take the reference score of **25.02%** to **50.41%**. See [Shapley attribution](feature-shapley.md) for how the reference affects the result.

## Save the analysis

```python
analysis.feature_response("Call Failure", [0, 2, 5, 10, 15])
analysis.dashboard().save_html("churn.html")
```

Open `churn.html` locally. Review displayed values before sharing. The public [playground](index.html) hides unrelated customer inputs. To explain your own predictions, start with [your fitted model](prediction-analysis.md#choose-the-fit).
