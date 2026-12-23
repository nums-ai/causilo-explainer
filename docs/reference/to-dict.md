# to_dict()

Export the current analysis or one result as a detached, JSON-compatible dictionary.

## Returns

An analysis includes predictions, probabilities, the selected class and usage. A focused view includes its position and score. Only completed methods appear. A result exports its own public fields.

## Format

Series preserve their `index` and `data`. Tables also store `columns` and `column_names`. Duplicate labels retain their order. Non-string mapping keys use key/value records. Missing and non-finite values become `None`.

## Scope

Views keep the latest scenarios, attribution and search, one sweep per grid and accumulated removals. Export the view where the work ran. Snapshots omit the fitted model, training table, internal search trace and HTML. Review labels and edited values before sharing.

## Example

```python
effects = analysis.feature_effects()
result = effects.to_dict()
print(result["contributions"]["index"][:2])
print("feature_effects" in analysis.to_dict())
```

```text
['Call Failure', 'Complains']
True
```
