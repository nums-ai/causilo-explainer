# feature_response()

Sweep one or two features while holding the other inputs fixed. Compare individual curves or their average across queries.

## Parameters

- `feature` `Hashable | Mapping` A column name or a grid such as `{"visits": [3, 7], "tickets": [1, 4]}`. A two-feature grid evaluates every pair.
- `values` `Iterable` Ordered values for a single column. Omit with a mapping. For an inferred grid, a single query uses up to nine observed training values plus its current value. A batch uses up to nine query values.
- `max_evaluations` `int` Maximum number of query rows times grid points. A larger request raises `ValueError`.

## Returns

**One row and one feature** gives a `FeatureResponse` with `values`, `predictions` and `changes` from the original score.

**Multiple rows or two features** gives a `PartialDependence` with an `individual` table and an `average` Series. For two features, use `average.unstack()` to see the surface.

## Reading a curve

Only evaluated inputs have scores. The example falls at seven visits and rises again at nine. Use [what_if()](what-if.md) for a few specific combinations.

## Example

```python
curve = analysis.feature_response(
    "visits", [3, 5, 7, 9]
)
for x, y in zip(
    curve.values, curve.predictions
):
    print(f"{x} visits   {y:.2%}")
```

```text
3 visits   61.50%
5 visits   60.09%
7 visits   47.61%
9 visits   63.17%
```
