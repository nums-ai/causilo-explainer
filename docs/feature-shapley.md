# Shapley attribution

Compare the score with a baseline, then divide the difference among input features or training rows.

## Feature Shapley

A feature's contribution is its average marginal change across orders in
which features are revealed. The baseline plus all contributions reconstructs
the explained score. Classification uses one probability, so a contribution
of 0.05 means five percentage points. This describes the fitted model.

```python
from causilo_explainer import Explainer, FeatureShapley

settings = FeatureShapley(
    masker="background", background=X_train.iloc[:16], estimator="exact"
)
one = Explainer(model, context=(X_train, y_train)).analyze(
    X_test.iloc[[0]], class_label="churn", shapley=settings
)
effects = one.feature_effects()
print(effects.baseline, effects.contributions, effects.prediction)
```

- With a training table, the default fills hidden features from up to 16
  training rows sampled with seed 0. Each replacement uses one donor row.
- With a fitted model alone, hidden features default to missing values.
  Supply a background to ask a different question. Background columns must
  match the query features.
- The default estimates contributions with 128 sampled orders and seed 0.
  `standard_errors` measures sampling uncertainty over orders. Explicit
  `FeatureShapley` settings accept `random_state` for reproducibility.
- Exact enumeration supports at most 10 features and considers all subsets.
  The number of rows scored also scales with background size. Use
  `batch_size` to bound each scoring call.

## Context Shapley

Training rows can also be the players. Hold a reference subset fixed and
measure the additional rows' contributions above the reference prediction.

```python
context = one.context_contributions(reference_positions=list(range(10)))
print(context.baseline, context.contributions, context.prediction)
```

The reference must be nonempty, leave at least one row to attribute and
support a valid fit. For classification, include at least two classes.
Positions are zero-based. With the 12-row example in the README, prefer
a larger reference such as `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` to reduce cost.

Each distinct subset requires a fit. Exact enumeration is limited to ten
additional rows. For larger sets use `n_permutations` (at least two) and
`random_state`. For a cheaper question, `one.context_effects([0, 1])`
evaluates two individual removals from the full training table.
