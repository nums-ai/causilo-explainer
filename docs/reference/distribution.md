# distribution()

Connect a feature's signed contributions to its observed query values after [global_effects()](global-effects.md).

## Parameters

- `feature` `Hashable` A feature in the original query table.

## Returns

A copy with `query_position`, `value`, `contribution` and optional `group`. The original index is preserved, including duplicate labels. This lookup needs no inference.

## Sharing

The returned table contains input values. Global result exports leave the original feature table private. Group labels and query index labels can still identify records.

## Example

```python
result = analysis.global_effects(groupby=groups)
table = result.distribution("PAY_0")
print(len(table))
print(int(table["value"].gt(0).sum()))
```

```text
16
4
```
