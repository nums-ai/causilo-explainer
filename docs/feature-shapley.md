# Shapley attribution

Compare the score with a baseline, then divide the difference among input features.

## Feature Shapley

After [setup](getting-started.md#install), try exact enumeration on Auto MPG. A feature's contribution is its average marginal change across orders in
which features are revealed. The baseline plus all contributions reconstructs
the explained score. Classification uses one probability, so a contribution
of 0.05 means five percentage points. This describes the fitted model.

```python
from causilo import CausiloRegressor
from causilo_explainer import Explainer, FeatureShapley
from examples.real_tables import load_case

X_train, y_train, car = load_case("small")
model = CausiloRegressor(mode="light", device="cpu").fit(X_train, y_train)

settings = FeatureShapley(
    masker="background", background=X_train.iloc[:16], estimator="exact"
)
one = Explainer(model, context=(X_train, y_train)).analyze(
    car, shapley=settings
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

## Quality presets

```python
one = Explainer(model, context=(X_train, y_train)).analyze(
    car
)
preview = one.estimate_cost("feature_effects", quality="balanced")
print(preview["rows_scored"])
effects = one.feature_effects(quality="balanced", max_scored_rows=20_000)
print(effects.estimator, effects.stopped_early)
```

Use these calls with an analysis created without custom `shapley` settings.
With up to ten features the preset uses exact enumeration when its
scoring cost is no larger than the paired upper bound.

| Preset | Paths with 16 donors | Probability SE | Regression SE relative to largest absolute effect |
| --- | ---: | ---: | ---: |
| `fast` | 128 | 1 pp | 5% |
| `balanced` | 256 | 0.5 pp | 2% |
| `high` | 512 | 0.2 pp | 1% |

One round pairs an order and its reverse for each reference row. The
path budget rounds up to whole rounds, with a minimum of four. Sampling
checks after 4, 8, 16 and subsequent doublings. It can stop early when
every standard error meets the threshold and the two halves agree on
the leading set of up to three features above that threshold.

Standard errors use independent round averages. They describe permutation
variation conditional on the reference. They exclude model uncertainty
and variation from choosing a different cohort. The thresholds are
stopping heuristics, so check `standard_errors` even at the path limit.
With 16 donors, `fast` already uses its budget in the first four rounds.

## Compare against exact attribution

Run [compare_estimators.py](https://github.com/nums-ai/causilo-explainer/blob/main/examples/compare_estimators.py)
to compare the presets against all 128 masks for the seven Auto MPG features.
The script holds the 16 reference rows fixed and reports absolute error
in MPG, work and elapsed time. Results depend on the
data, seed, hardware and model. Increasing the path budget need not
reduce the error on a particular query.
