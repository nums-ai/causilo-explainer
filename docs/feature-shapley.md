# Feature Shapley for regression

Explain a query with the context actually selected for its prediction.
A masked query can have different nearest neighbors. Running the whole
predictor again on each mask would mix feature effects with context selection.

## Python API

Run the [offline example](../examples/interpretability/feature_shapley.py)
from the repository root with `python examples/interpretability/feature_shapley.py`.
For a fitted regression predictor, use

```python
from tfm_toolkit.interpretability import FeatureShapley

run = predictor.predict_with_context(X_query, retain_for_explanation=True)
explainer = FeatureShapley(
    masker="background", background=X_reference,
    estimator="permutation", n_permutations=128, random_state=42, batch_size=256,
)
result = explainer.explain(run)
print(result.base_values, result.values, result.standard_errors)
```

The backend must declare `task = "regression"` and return finite numeric
predictions independent of other rows in the batch. Each prepared callable
must remain valid after subsequent preparations. A retained run keeps one
callable per distinct context alive. For many distinct contexts, explain
small groups of queries and release the runs to free memory. Treat retained
inputs as read-only. The full query must reproduce its recorded prediction
within `rtol=1e-6, atol=1e-8`. After that check, the recorded value anchors
the decomposition.

## Choosing a baseline

- `masker="missing"` sets absent features to pandas missing values. The
  baseline is the all-missing prediction. Use this only when the backend
  supports missing values for every column. Missingness itself can carry
  signal. In the example the first baseline is -2 and the contributions
  are 6 and 4, giving a prediction of 8.
- `masker="background"` replaces all absent features together from one
  reference row at a time, then averages predictions uniformly over rows.
  Supply a nonempty DataFrame with the same features and compatible types.
  The baseline is the mean reference prediction under this query's context.
  Choose a meaningful reference population. Hybrid rows can still be
  unrealistic when features are dependent.

Each row of `values` gives signed contributions in fitted column order.
Add their sum to `base_values` to recover `predictions` up to rounding.
Rows follow query position, including repeated index labels. These values
describe model behavior under the chosen masking rule. They cannot establish
causality or quantify how much each context row contributed.

## Compute and uncertainty

- `estimator="exact"` scores all 2^d subsets for d ≤ 10 and returns
  `standard_errors=None`.
- `estimator="permutation"` samples independent random feature orders
  (default 128, minimum 2). Each feature receives its mean marginal change
  along the paths. Standard errors measure Monte Carlo variation across
  permutations only. Set `random_state` for reproducibility.

The implementation scores each distinct subset once per query. For M
subsets and B background rows this costs (M - 1) × B + 1 scored rows.
Missing masking costs M. `n_evaluations` counts these rows across queries.
`batch_size` bounds rows per backend call. The subset plan and scores are
held in memory per query.

## Acceptance cases

| Case | Expected behavior |
| --- | --- |
| Interaction with a known decomposition | Exact values split the interaction equally and sum to the prediction minus baseline. |
| Supplied background | Each masked row uses a single donor. Average predictions over all donors. |
| Seeded permutations | Repeated calls agree and each path telescopes to the same prediction difference. |
| Per-query context with duplicate indices | Use the original prepared predictor at each query position, without selecting or fitting again. |
| Missing support unavailable | Surface prediction failure. Never silently switch the baseline. |
| Class labels, missing run state or changed prediction | Reject the explanation. |

Run `python -m unittest discover -s tests` for offline checks. The synthetic
tests cover the Python interface. No agent or model quality claim is made.

## Sources & license

The [SHAP paper](https://arxiv.org/abs/1705.07874) provides the additive
attribution framework. [Causilo PR #34](https://github.com/nums-ai/causilo/pull/34)
is a method reference for missing masking. The subset and permutation
estimators are implemented here with NumPy and pandas. The example uses
synthetic data and an offline backend. For optional Causilo usage see the
[shared registry](licensing.md#shared-registry).
