# feature_effects()

Explain why a single score differs from its baseline. Each feature receives a signed Shapley contribution. This measures feature importance for one prediction.

## Parameters

- `quality` `str` Choose `"fast"`, `"balanced"` or `"high"` for paired sampling or cheaper exact enumeration. Omit to keep the default or custom `FeatureShapley` settings.
- `max_scored_rows` `int` Optional limit on the [upper bound](estimate-cost.md) for additional rows scored, including a possible replay. Zero permits cached results only.

## Returns

`FeatureEffects` for the focused query. Call [row()](row.md) first when working with a batch.

- `baseline` The score with all features hidden.
- `contributions` A Series indexed by feature. Add these values to the baseline to recover `prediction`.
- `standard_errors` Sampling uncertainty across permutations, or `None` with exact enumeration.
- `reference` The reference kind, display label, number of rows, population size and sampling seed. The reference rows stay out of the export.
- `estimator`, `n_permutations`, `random_state` and `n_evaluations` describe the estimate and the rows scored.
- `quality` and `stopped_early` show the requested preset and whether sampling stopped before its limit. Read the [stopping criteria](../feature-shapley.md#quality-presets).

## Choosing a baseline

With context, hidden features use up to 16 sampled training rows. Without context, they use missing values. Pass `reference=cohort` to [Explainer](explainer.md) to compare against a particular population. The default averages 128 orders with seed 0. Supply [FeatureShapley](feature-shapley.md) to change these settings.

## Model work

The first call scores masked inputs. Calls for the same row, class and quality share the result across views. A positive contribution explains part of the original score. Use [feature_response()](feature-response.md) to measure the effect of increasing a value.

## Example

```python
effects = analysis.feature_effects()
print(f"Baseline {effects.baseline:.2%}")
values = effects.contributions
for k in values.abs().nlargest(3).index:
    print(f"{k} {values[k] * 100:+.2f} pp")
```

```text
Baseline 25.02%
Status +18.17 pp
Call Failure -16.99 pp
Frequency of use +10.39 pp
```
