# save_html()

Write a self-contained, interactive dashboard to disk. Open it locally in a browser with JavaScript enabled.

## Parameters

- `path` `str | Path` Output file. Missing parent directories are created. An existing file at this path is overwritten.
- `fragment` `bool` Use `True` to save embeddable markup. Leave the default for a standalone file.

## Returns

A `pathlib.Path` pointing to the written file. The file works offline and needs no model checkpoint. For markup in memory, use [to_html()](to-html.md).

## Sharing

The file contains the displayed data and evaluated alternatives. Anyone with the file can inspect those values. Review the snapshot before publishing it.

## Example

```python
analysis.what_if({"Tariff Plan": 2})
view = analysis.dashboard()
path = view.save_html("reports/churn.html")
print(path.name)
```

```text
churn.html
```
