# API reference

Start with a fitted model. Each method answers one question and returns data you can inspect, export or plot.

## Explainer

```python
from causilo_explainer import Explainer

analysis = Explainer(model).analyze(X_test)
first = analysis.row(0)
print(first.prediction)
```

[Explainer](reference/explainer.md) wraps your model. [analyze()](reference/analyze.md) predicts once and returns a [PredictionAnalysis](reference/prediction-analysis.md). Use [row()](reference/row.md) to select a query. For a complete runnable example, see the [quickstart](getting-started.md).

## PredictionAnalysis

| What do you need? | Read |
| --- | --- |
| Labels or regression means | `analysis.predictions` |
| Every class probability | `analysis.probabilities` |
| Scores for one class or regression | `analysis.scores` |
| Score for a single query | `first.prediction` |
| Extra work before running an analysis | [estimate_cost()](reference/estimate-cost.md) |
| Model calls, time and cache hits | [usage()](reference/usage.md) |

## Analysis methods

| Question | Method |
| --- | --- |
| Why this score? | [feature_effects()](reference/feature-effects.md) |
| Which features matter across queries or groups? | [global_effects()](reference/global-effects.md) |
| Where do signed contributions change with the input? | [distribution()](reference/distribution.md) |
| What happens across a range of values? | [feature_response()](reference/feature-response.md) |
| What if I edit these inputs together? | [what_if()](reference/what-if.md) |
| Which edits reach my target? | [counterfactuals()](reference/counterfactuals.md) |
| What changes without one training row? | [context_effects()](reference/context-effects.md) |
| What did each row add to a reference set? | [context_contributions()](reference/context-contributions.md) |

Configure feature attribution with [FeatureShapley](reference/feature-shapley.md). Training-row methods require the original `context=(X_train, y_train)`.

## PredictionDashboard

Use [dashboard()](reference/dashboard.md) for all completed work in a view, or [plot()](reference/plot.md) for one result. [save_html()](reference/save-html.md) writes a standalone file. [to_html()](reference/to-html.md) returns a string for embedding.

## Data exports

Use [to_dataframe()](reference/to-dataframe.md) on one result. Both results and analyses support [to_dict()](reference/to-dict.md) and [to_json()](reference/to-json.md). All public result types are available from `causilo_explainer`.
