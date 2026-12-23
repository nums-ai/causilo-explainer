# counterfactuals()

Find small input edits that bring a single prediction to a target. Supply exactly one of `allowed_values` or `features`.

## Parameters

- `target` `float` Inclusive threshold. For classification use a probability from 0 to 1. For regression use the units of the prediction.
- `allowed_values` `Mapping` Candidate values for each editable feature. The search can leave any feature unchanged. All other columns stay fixed.
- `features` `Sequence` Editable columns whose values should be inferred from the original training context.
- `direction` `str` Use `"at_most"` for scores at or below the target, or `"at_least"` for scores at or above it.
- `max_evaluations` `int` Positive edit budget, including cache hits. The search tries fewer changed features first.
- `top_k` `int` Maximum matches to return. Must be positive. This limit affects the output size, independently of the evaluation budget.

## Returns

`Counterfactuals` includes a tuple of `candidates`, the count `n_evaluations` and the flag `search_complete`. Each `Counterfactual` contains `changes`, `prediction` and `distance`.

## Ranking

Candidates sort by the number of edits, then by distance. Numeric edits contribute absolute change divided by the range including the original value. Categorical changes cost one. Distances add across features.

## Empty results

An empty tuple means none of the evaluated edits qualified. Check `search_complete` for budget exhaustion. When the original already qualifies, you get one unchanged candidate and zero evaluations. Check real-world feasibility separately.

## Example

```python
matches = analysis.counterfactuals(
    target=0.4,
    allowed_values={
        "visits": [5, 7, 9],
        "tickets": [1, 2],
    },
)
if matches.candidates:
    best = matches.candidates[0]
    print(best.changes)
    print(f"{best.prediction:.2%}")
print(matches.search_complete)
```

```text
{'tickets': 2}
23.88%
True
```
