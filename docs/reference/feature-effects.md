# feature_effects()

Explain why a single score differs from its baseline. Each feature receives a signed Shapley contribution. This measures feature importance for one prediction.

## Returns

`FeatureEffects` for the focused query. Call [row()](row.md) first when working with a batch.

- `baseline` The score with all features hidden.
- `contributions` A Series indexed by feature. Add these values to the baseline to recover `prediction`.
- `standard_errors` Sampling uncertainty across permutations, or `None` with exact enumeration.
- `reference` The reference kind, display label, number of rows, population size and sampling seed. The reference rows stay out of the export.
- `estimator`, `n_permutations`, `random_state` and `n_evaluations` describe the estimate and the rows scored.

## Choosing a baseline

With context, hidden features use up to 16 sampled training rows. Without context, they use missing values. Pass `reference=cohort` to [Explainer](explainer.md) to compare against a particular population. The default averages 128 orders with seed 0. Supply [FeatureShapley](feature-shapley.md) to change these settings.

## Model work

The first call scores masked inputs. Repeating the call in the same view reuses the result. A positive contribution explains part of the original score. Use [feature_response()](feature-response.md) to measure the effect of increasing a value.

## Example

```python
effects = analysis.feature_effects()
print(f"Baseline {effects.baseline:.2%}")
for k, v in effects.contributions.items():
    print(f"{k} {v * 100:+.2f} pp")
```

```text
Baseline 26.44%
visits +3.19 pp
tickets +31.87 pp
```
