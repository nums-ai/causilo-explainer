# what_if()

Score specific edits to one or more inputs. Each scenario starts from the original query and uses the same fitted model.

## Parameters

- `scenarios` `Mapping` Map existing columns to scalar values for one edit, or names to edit mappings for several scenarios. A single flat mapping creates a scenario called `edited`.
- `max_evaluations` `int` Maximum number of queries times scenarios. A larger request raises `ValueError`.
- `validate_edit` `Callable` Receives a copy of the edited DataFrame. Return an aligned boolean Series. Every row of every scenario must pass before scoring.

## Returns

`WhatIf` contains an `original` Series and two tables, `predictions` and `changes`, with scenarios as columns. For one row and one scenario, use the scalar properties `prediction` and `change`.

## Compare scenarios

Pass `{"more visits": {"visits": 7}, "both": {"visits": 7, "tickets": 1}}` to compare two scenarios. To look for an edit that meets a threshold, use [counterfactuals()](counterfactuals.md).

Full-batch replays share up to 10,000 recent scores with focused row views. Each reuse requires the same class, edit and input representation. The validation callback still runs for each new request.

## Example

```python
edit = analysis.what_if({"visits": 7})
print(f"{analysis.prediction:.2%}")
print(f"{edit.prediction:.2%}")
print(f"{100 * edit.change:+.2f} pp")
```

```text
61.50%
47.61%
-13.89 pp
```
