"""Expand a finite edit domain without constructing its Cartesian product."""

from collections.abc import Mapping
from decimal import Decimal
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

MAX_AXIS = 10_000


def _number(value, key):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{key} must be a finite number.")
    return value


def _range(rule, dtype):
    if "min" not in rule or "max" not in rule:
        raise ValueError("Provide both min and max, or supply values.")
    low = _number(rule["min"], "min")
    high = _number(rule["max"], "max")
    if low > high:
        raise ValueError("min must not exceed max.")
    if "step" not in rule:
        if not isfinite(float(high) - float(low)):
            raise ValueError("Choose a smaller numeric range.")
        points = np.linspace(float(low), float(high), 11)
        if pd.api.types.is_integer_dtype(dtype) and float(low).is_integer() and float(high).is_integer():
            return [round(x) for x in points]
        return points.tolist()

    step = _number(rule["step"], "step")
    if step <= 0:
        raise ValueError("step must be positive.")
    # Decimal steps keep inclusive endpoints such as 0.3 on a 0.1 grid.
    start, stop, stride = (Decimal(str(x)) for x in (low, high, step))
    if start + MAX_AXIS * stride <= stop:
        raise ValueError(f"Choose a larger step, at most {MAX_AXIS} values per feature.")
    count = int((stop - start) // stride) + 1
    cast = int if float(low).is_integer() and float(step).is_integer() else float
    return [cast(start + i * stride) for i in range(count)]


def edit_domain(query, constraints):
    if not isinstance(constraints, Mapping) or not constraints:
        raise ValueError("Supply a mapping of editable features to constraints.")
    grids = {}
    costs = {}
    for name, rule in constraints.items():
        if name not in query.columns:
            raise ValueError(f"Unknown feature {name!r}.")
        if not isinstance(rule, Mapping) or set(rule) - {
            "values",
            "min",
            "max",
            "step",
            "mutable",
            "cost",
        }:
            raise ValueError(f"Invalid constraints for {name!r}.")
        if not isinstance(rule.get("mutable", True), bool):
            raise ValueError("mutable must be a boolean.")
        if not rule.get("mutable", True):
            if len(rule) > 1:
                raise ValueError("An immutable feature cannot have edit settings.")
            continue
        if "cost" in rule:
            cost = _number(rule["cost"], "cost")
            if cost <= 0:
                raise ValueError("cost must be positive.")
            costs[name] = float(cost)
        if "values" in rule:
            if {"min", "max", "step"}.intersection(rule):
                raise ValueError("Choose explicit values or a numeric range.")
            grids[name] = rule["values"]
        else:
            grids[name] = _range(rule, query[name].dtype)
    if not grids:
        raise ValueError("Specify at least one mutable feature.")
    return grids, costs
