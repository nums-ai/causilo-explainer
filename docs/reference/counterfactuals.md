# counterfactuals()

Find input edits that bring a single prediction to a target. Supply one of `allowed_values`, `features` or `constraints`.

## Parameters

- `target` `float` Inclusive threshold. For classification use a probability from 0 to 1. For regression use the units of the prediction.
- `allowed_values` `Mapping` Candidate values for each editable feature. The search can leave any feature unchanged. All other columns stay fixed.
- `features` `Sequence` Editable columns whose values should be inferred from the original training context.
- `constraints` `Mapping` Rules by feature. Use `{"values": ["basic", "plus"]}` or `{"min": 1, "max": 7, "step": 2}`. Unlisted features and those with `{"mutable": False}` stay fixed. Add a positive `cost` multiplier to an editable feature to rank by weighted cost.
- `direction` `str` Use `"at_most"` for scores at or below the target, or `"at_least"` for scores at or above it.
- `max_evaluations` `int` Positive proposal budget, including cache hits and proposals rejected by the callback.
- `top_k` `int` Maximum matches to return. Must be positive. This limit affects the output size, independently of the evaluation budget.
- `validate_edit` `Callable` Check a copy of the original row and each proposed row. Return a boolean Series with the same index. False or missing values exclude the proposal before scoring.
- `diverse` `bool` Show one match per distinct set of changed features first, then fill any remaining slots in rank order.

## Returns

`Counterfactuals` includes `candidates`, `n_evaluations` for accepted proposals, `n_rejected` and `search_complete`. Each candidate has `changes`, `prediction`, `distance` and `cost`.

## Ranking

By default matches sort by edit count, then normalized distance. Numeric distance is absolute change divided by the range including the original value. Categorical distance is one. If you supply costs, the weighted sum of these distances ranks first, followed by edit count and distance. Unspecified multipliers are one.

## Search limits

Ranges start at `min` and stop at or before `max`. Without `step` the grid uses up to 11 evenly spaced points, rounded on integer columns with integral bounds. Each feature allows at most 10,000 options. The original value can always stay unchanged unless the validator rejects the row.

The search alternates nearby and far values across features. Measured single edits guide which combinations to try first. Under a small budget a promising combination can be tried before all single edits. Every returned change is scored jointly, with the original context fixed.

## Empty results

An empty tuple means none of the evaluated edits qualified. Check `search_complete` for budget exhaustion. When the original already qualifies and passes validation, you get one unchanged candidate and zero evaluations. The model describes a hypothetical input. Verify real-world feasibility separately.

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
