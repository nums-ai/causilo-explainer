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
result = analysis.global_effects()
table = result.distribution("tickets")
print(table["value"].tolist())
print(f"{table.contribution.iat[0] * 100:+.2f} pp")
```

```text
[4]
+31.87 pp
```
