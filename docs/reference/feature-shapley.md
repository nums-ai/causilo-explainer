# FeatureShapley

Configure the baseline and estimation method used by [feature_effects()](feature-effects.md) and [global_effects()](global-effects.md). Pass this object as `shapley` to [analyze()](analyze.md).

## Parameters

- `masker` `str` Use `"missing"` to hide features with missing values or `"background"` to substitute values from a donor row.
- `background` `DataFrame` Required only for the background masker. Supply a nonempty table with matching feature columns.
- `estimator` `str` Use `"permutation"` to sample orders or `"exact"` to enumerate subsets of up to ten features.
- `n_permutations` `int` Number of sampled orders. Supply at least two to estimate standard errors.
- `random_state` `int` Nonnegative seed for reproducible sampling. Set explicitly when constructing your own configuration.
- `batch_size` `int` Positive limit on masked rows per scoring call. A larger background increases total work.

## Returns

A `FeatureShapley` configuration. Creating it runs no inference. When you omit this configuration, the explainer uses seed 0 and selects a masker based on the reference and context. Custom settings cannot be combined with explicit reference options or a quality preset.

## Interpretation

Changing the background changes the question. Compare effects only when the baseline definition is meaningful for both queries. See [Shapley attribution](../feature-shapley.md).

## Example

```python
from causilo_explainer import FeatureShapley

settings = FeatureShapley(
    masker="background",
    background=X.sample(n=4, random_state=42),
    n_permutations=16, random_state=42, batch_size=512,
)
one = explainer.analyze(
    customer, class_label="churn", shapley=settings
)
print(f"{one.feature_effects().baseline:.2%}")
```

```text
25.02%
```
