# to_json()

Serialize the current analysis or a single result as a JSON string. No model calls run during export.

## Parameters

- `indent` `int` Number of spaces per level. Omit for single-line output. Pass `2` for a human-readable file.

## Returns

A `str` containing the same fields as [to_dict()](to-dict.md). Missing and non-finite numbers become `null`. Unicode labels are preserved.

## Sharing

Review the payload for edited values and identifying labels before sending it elsewhere. For a browser view, call [plot()](plot.md) on a result.

## Example

```python
import json

text = analysis.to_json(indent=2)
data = json.loads(text)
print(data["class_label"])
print(round(data["prediction"], 4))
```

```text
churn
0.5041
```
