# plot()

Build a notebook or browser view for a single result, such as feature effects or a counterfactual search.

## Returns

A `PredictionDashboard` containing the computed result. The `result` attribute provides the underlying data. No inference runs during rendering.

## Display options

Display the returned object in a notebook or call [save_html()](save-html.md). Results returned by the analysis also support direct HTML export. To combine several results, call [dashboard()](dashboard.md) on the analysis.

## Example

```python
effects = analysis.feature_effects()
chart = effects.plot()
print(chart.save_html("effects.html"))
```

```text
effects.html
```
