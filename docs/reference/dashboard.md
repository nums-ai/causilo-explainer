# dashboard()

Combine the original prediction with the analyses already computed in this view. Display the result in a notebook or export it as interactive HTML.

## Parameters

- `context_labels` `Mapping[int, str]` Optional public descriptions for removed training rows, keyed by original zero-based position. Without labels, the view identifies rows by position.

## Returns

A `PredictionDashboard` snapshot. Call [save_html()](save-html.md) to write a standalone file or [to_html()](to-html.md) to get markup. See the [playground](https://nums-ai.github.io/causilo-explainer/index.html) for a complete example.

## Which panels appear?

Run methods on this same view first. The dashboard includes their latest results, with accumulated row removals and separate feature grids. Build a new snapshot to include later work. For just one result, use [plot()](plot.md).

## Sharing

No additional inference runs in the browser. Only evaluated points and candidates are interactive. Check labels, displayed inputs, predictions and evaluated edits before sharing.

## Example

```python
analysis.feature_effects()
analysis.feature_response(
    "Call Failure", [0, 2, 5, 10, 15]
)
view = analysis.dashboard()
print(view.save_html("churn.html"))
```

```text
churn.html
```
