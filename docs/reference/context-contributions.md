# context_contributions()

Attribute the difference between a fixed reference fit and the full prediction to the remaining training rows using Shapley values.

## Parameters

- `reference_positions` `Sequence[int]` Nonempty set of unique, active training positions held fixed. Leave at least one row outside the reference. Classification needs at least two classes in the reference fit.
- `n_permutations` `int` Omit for exact enumeration of up to ten non-reference rows. For sampling, use at least two orders.
- `random_state` `int` Seed used to sample row orders.
- `max_evaluations` `int` Optional positive limit on the estimated number of subset fits. The one-time context check is separate.

## Returns

`ContextContributions` includes the reference `baseline`, per-row `contributions`, `standard_errors` for sampled orders, the original `prediction` and `n_evaluations`.

## Model work

Supply the training context and focus on one query. With `d` rows outside the reference, exact enumeration needs `2**d - 1` subset fits. Preview with [estimate_cost()](estimate-cost.md). Repeating the same request reuses the result. For individual removals, see [context_effects()](context-effects.md).

## Example

```python
rows = analysis.context_contributions(
    reference_positions=list(range(10))
)
for i, v in rows.contributions.items():
    print(f"Row {i}  {v * 100:+.2f} pp")
```

```text
Row 10  +1.51 pp
Row 11  -3.15 pp
```
