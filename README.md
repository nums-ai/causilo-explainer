# TFM Toolkit

![Status: experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental repository.** APIs, tools, and results are subject to change without notice.

TFM Toolkit helps researchers and AI agents choose which labeled rows a
tabular foundation model sees, then explore what drives its predictions.

## How it works

```mermaid
flowchart LR
    A[Tabular data] --> B[Context Engineering]
    B --> C[TFM Prediction]
    C --> D["analyze(run)"]
    D --> E["Compare rows"]
    E --> F["Focus on one row"]
    D --> F
```

Choose context before prediction. After prediction, start with the question
you want to answer. Each input edit keeps the original context fixed.

| Question | Python call |
| --- | --- |
| Which labeled examples should the model see? | [`NearestContext(...)`](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md) |
| How does the score respond to an input? | `analysis.feature_response("temperature")` |
| What if several inputs change together? | `analysis.what_if({"temperature": 4, "pressure": 2})` |
| Which inputs contributed to one prediction? | `one.feature_effects()` |
| Which examples mattered to that prediction? | `one.context_effects()` |
| Which edits could bring the score up to 9? | `one.counterfactuals(target=9, direction="at_least", features=["temperature"])` |

## Quickstart

Run the examples from the repository root.

Choose context, [explore one prediction](examples/interpretability/prediction_analysis.py)
and [compare several predictions](examples/interpretability/responses.py).

```sh
python -m pip install -e .
python examples/context_engineering/nearest_context.py
python examples/interpretability/prediction_analysis.py
python examples/interpretability/responses.py
```

These examples use synthetic data and run offline.

### Tool calling

Run the offline walkthrough to inspect eligible history, choose a context
policy and see which rows were applied.

```sh
python examples/context_engineering/agent_example.py
```

### Local Causilo inference

Install the optional extra and choose Causilo explicitly:

```sh
python -m pip install -e '.[causilo]'
python examples/context_engineering/nearest_context.py --backend causilo
```

Causilo downloads its checkpoint on first use. See the
[shared registry](docs/licensing.md#shared-registry) for checkpoint terms.

### Python API

To predict on your own CSV files, use the
[copyable Python example](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md#use-your-own-data).

With the optional Causilo extra installed, build a predictor for your labeled
context. `X_context` and `X_query` are pandas DataFrames with the same feature
columns. `y_context` is a Series aligned to `X_context`.

```python
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import analyze

# Choose the three nearest labeled rows for each query.
policy = NearestContext(n_neighbors=3)

# Predict and retain the selected context for explanation.
predictor = Predictor(backend=Causilo("regression", device="cpu"), context_policy=policy)
predictor.fit(X_context, y_context)
run = predictor.predict_with_context(X_query, retain_for_explanation=True)
print(run.predictions)

# Ask about one prediction. Positions start at zero.
one = analyze(run, query_position=0)
print(one.feature_effects().result.contributions)
print(one.context_effects().result.removals)
```

Use `predictor.predict(X_query)` for predictions alone. Omit `context_policy`
to use all labeled rows.

### Explore predictions

With the multi-row regression run from the [offline example](examples/interpretability/responses.py),
compare all rows and then focus on one. Each call computes only the requested analysis.

```python
analysis = analyze(run)
response = analysis.feature_response("temperature", [1, 5, 9]).result
print(response.average)     # Mean score at each temperature
print(response.individual)  # One response per query
analysis.what_if({"temperature": 5, "pressure": 2})
analysis.dashboard().save_html("comparison.html")

one = analysis.row(0)
one.feature_effects()
one.context_effects()
one.feature_response("temperature")
one.what_if({"warmer": {"temperature": 5}, "cooler": {"temperature": 0}})
one.counterfactuals(target=10, direction="at_least", features=["temperature"])
one.dashboard()
```

For a single query, start directly with `one = analyze(run)`. For multiple
classification queries, choose one probability with `analyze(run, class_label="churn")`.
Use `.result` for Python data and `.dashboard()` to revisit completed work.

See the [analysis guide](docs/prediction-analysis.md#explore-one-question-at-a-time)
for grid defaults and search limits, the [interactive example](examples/interpretability/interactive_prediction_analysis.py)
for a classification dashboard and [Feature Shapley](docs/feature-shapley.md)
for attribution details.

## Tools

[Per-Query Context Selection](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
is the reference tool. Its README ties together the modeling decision, public
Python API, tool-call contract, acceptance cases and offline benchmark.

## Contributing

See [Contributing](CONTRIBUTING.md), [Architecture](docs/architecture.md) and
[Tool design](docs/tool-design.md).
