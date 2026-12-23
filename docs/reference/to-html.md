# to_html()

Render an interactive snapshot as an HTML string. Use a standalone document or embed a fragment in a host that allows scripts.

## Parameters

- `fragment` `bool` Set to `True` to return only the scoped markup, styles, data and JavaScript for the view. The default includes the full document.

## Returns

A `str` with inline assets and the data needed for offline interactions. Each render creates unique element IDs. The browser never invokes Python.

## Embedding

Use a host that executes the embedded script. A notebook or content policy that blocks JavaScript may show an empty view. Try [save_html()](save-html.md) to open the document directly. Review all embedded input values before sharing.

## Example

```python
analysis.feature_effects()
view = analysis.dashboard()
html = view.to_html(fragment=True)
print(html.startswith("<section"))
```

```text
True
```
