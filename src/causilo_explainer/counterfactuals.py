"""Search allowed query edits that meet a prediction threshold."""

from collections.abc import Hashable, Iterable, Mapping, Set
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations, islice, product
from numbers import Integral, Real
from typing import Literal

import numpy as np
import pandas as pd

from ._constraints import MAX_AXIS
from ._prediction import PredictionRun, PredictionTarget
from ._replay import _edit_groups, _edited_rows, _same_value, _validate_values, score_edits
from ._result import AnalysisResult
from .responses import _approved


@dataclass(frozen=True)
class Counterfactual:
    changes: dict[Hashable, object]
    prediction: float
    distance: float
    cost: float = 0.0


@dataclass(frozen=True)
class Counterfactuals(AnalysisResult):
    prediction: float
    class_label: object
    candidates: tuple[Counterfactual, ...]
    n_evaluations: int
    search_complete: bool
    target: float
    direction: Literal["at_least", "at_most"]
    top_k: int
    n_rejected: int = 0
    weighted: bool = False
    diverse: bool = False
    original_valid: bool = True
    _trace: tuple[Counterfactual, ...] = field(default=(), repr=False, compare=False)

    @property
    def distances(self) -> tuple[float, ...]:
        return tuple(item.distance for item in self.candidates)

    def to_dataframe(self) -> pd.DataFrame:
        table = pd.DataFrame(
            [(deepcopy(item.changes), item.prediction, item.distance) for item in self.candidates],
            columns=["changes", "prediction", "distance"],
        )
        if self.weighted:
            table["cost"] = [item.cost for item in self.candidates]
        return table


def counterfactuals(
    run: PredictionRun,
    *,
    target: float,
    direction: Literal["at_least", "at_most"],
    allowed_values: Mapping[Hashable, Iterable],
    query_position: int | None = None,
    class_label: Hashable | None = None,
    max_evaluations: int = 1024,
    top_k: int = 5,
) -> Counterfactuals:
    """Search a finite grid with context fixed, trying fewer edits first."""
    outcome = PredictionTarget.select(run, query_position, class_label)
    return _search(outcome, target, direction, allowed_values, max_evaluations, top_k)


def _search(
    outcome,
    target,
    direction,
    allowed_values,
    max_evaluations,
    top_k,
    *,
    cache=None,
    costs=None,
    validate_edit=None,
    diverse=False,
) -> Counterfactuals:
    if direction not in ("at_least", "at_most"):
        raise ValueError("Choose direction='at_least' or 'at_most'.")
    if isinstance(target, bool) or not isinstance(target, Real) or not np.isfinite(float(target)):
        raise ValueError("Supply a finite numeric target.")
    if outcome.run.probabilities is not None and not 0 <= target <= 1:
        raise ValueError("Class probability targets must be in [0, 1].")
    for value, name in [(max_evaluations, "max_evaluations"), (top_k, "top_k")]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not isinstance(allowed_values, Mapping) or not allowed_values:
        raise ValueError("Supply allowed values for at least one feature.")
    if not isinstance(diverse, bool):
        raise ValueError("diverse must be a boolean.")
    if validate_edit is not None and not callable(validate_edit):
        raise ValueError("validate_edit must be callable.")

    query = outcome.query
    costs = costs or {}
    for feature in allowed_values:
        if feature not in query.columns:
            raise ValueError(f"Unknown feature {feature!r}.")
    # Use the input schema, independent of the order of the supplied mapping.
    choices = {}
    for feature in query.columns:
        if feature in allowed_values:
            options = _options(query[feature], allowed_values[feature])
            if options:
                choices[feature] = options

    def meets(score):
        return score >= target if direction == "at_least" else score <= target

    original_valid = validate_edit is None or _approved(query.copy(), validate_edit, "original")
    if original_valid and meets(outcome.prediction):
        return Counterfactuals(
            outcome.prediction,
            outcome.class_label,
            (Counterfactual({}, outcome.prediction, 0.0),),
            0,
            True,
            target,
            direction,
            top_k,
            diverse=diverse,
            weighted=bool(costs),
        )

    trace: list[Counterfactual] = []
    rejected = 0
    # Individual scores guide the order of joint proposals. Only a full
    # evaluation of the joint edit can qualify it for the returned list.
    gains = {}

    def evaluate(proposals, limit):
        nonlocal rejected
        for group in _batches(proposals, limit):
            accepted = []
            for changes, distance, cost in group:
                if validate_edit is not None:
                    signature = next(iter(_edit_groups(query, [changes])))
                    edited = _edited_rows(query, changes, dict(signature))
                    if not _approved(edited, validate_edit, "counterfactual"):
                        rejected += 1
                        continue
                accepted.append((changes, distance, cost))
            if not accepted:
                continue
            scores = score_edits(outcome, [edit for edit, _, _ in accepted], cache)
            for (changes, distance, cost), score in zip(accepted, scores):
                trace.append(Counterfactual(changes, float(score), distance, cost))
                if len(changes) == 1:
                    feature, value = next(iter(changes.items()))
                    gain = score - outcome.prediction
                    gains[feature, value] = gain if direction == "at_least" else -gain

    features = sorted(choices, key=lambda f: costs.get(f, 1.0))
    singles = _singles(features, choices, costs)
    single_limit = max_evaluations
    if len(choices) > 1 and sum(map(len, choices.values())) >= max_evaluations:
        single_limit = min(max_evaluations, max(len(features), (2 * max_evaluations + 2) // 3))
    evaluate(singles, single_limit)
    remaining = max_evaluations - len(trace) - rejected
    if remaining:
        evaluate(_joint(features, choices, costs, gains, remaining), remaining)
        evaluate(singles, max_evaluations - len(trace) - rejected)
    total = 1
    for axis in choices.values():
        total *= len(axis) + 1
        if total > max_evaluations + 1:
            break
    complete = total - 1 == len(trace) + rejected
    trace.sort(key=lambda c: (c.cost if costs else 0, len(c.changes), c.distance))
    candidates = [c for c in trace if meets(c.prediction)]
    if diverse:
        candidates = _diversify(candidates)
    return Counterfactuals(
        outcome.prediction,
        outcome.class_label,
        tuple(candidates[:top_k]),
        len(trace),
        complete,
        target,
        direction,
        top_k,
        n_rejected=rejected,
        diverse=diverse,
        weighted=bool(costs),
        original_valid=original_valid,
        _trace=tuple(trace),
    )


def _batches(proposals, limit):
    while limit:
        batch = list(islice(proposals, min(limit, 256)))
        if not batch:
            break
        yield batch
        limit -= len(batch)


def _diversify(candidates):
    seen = set()
    first, rest = [], []
    for item in candidates:
        key = frozenset(item.changes)
        (rest if key in seen else first).append(item)
        seen.add(key)
    return first + rest


def _options(column, values):
    original = column.iloc[0]
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("Supply an ordered iterable of allowed scalar values.")
    values = list(islice(values, MAX_AXIS + 1))
    if len(values) > MAX_AXIS:
        raise ValueError(f"Supply at most {MAX_AXIS} values per feature.")
    if not values:
        raise ValueError("Allowed values must be nonempty.")
    _validate_values(values)
    if isinstance(column.dtype, pd.CategoricalDtype):
        if any(value not in column.dtype.categories for value in values):
            raise ValueError(f"Unknown category for {column.name!r}.")
    typed = pd.api.types.is_object_dtype(column.dtype)
    values = list({(type(v) if typed else None, v): v for v in values}.values())
    numeric = all(
        isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)
        for value in [original, *values]
    )
    scale = 0.0
    if numeric:
        numbers = [float(original), *map(float, values)]
        scale = max(numbers) - min(numbers)
    options = [
        (value, abs(float(value) - float(original)) / scale if scale else 1.0)
        for value in values
        if not _same_value(value, original, typed=typed)
    ]
    return sorted(options, key=lambda pair: pair[1])


def _singles(features, choices, costs):
    """Visit each feature once per round, alternating near and far values."""
    active = list(features)
    i = 0
    while active:
        for feature in active:
            index = i // 2 if i % 2 == 0 else -(i // 2 + 1)
            value, distance = choices[feature][index]
            yield {feature: value}, distance, distance * costs.get(feature, 1.0)
        i += 1
        active = [f for f in active if len(choices[f]) > i]


def _joint(features, choices, costs, gains, limit):
    """Prioritize measured progress, and interleave feature sets at each edit count."""

    def priority(f, pair):
        value, distance = pair
        return -gains.get((f, value), 0.0), distance * costs.get(f, 1.0)

    axes = {f: tuple(sorted(choices[f], key=lambda p: priority(f, p))) for f in features}
    ordered = sorted(features, key=lambda f: priority(f, axes[f][0]))
    for count in range(2, len(ordered) + 1):
        active = [
            (cols, product(*(axes[f] for f in cols)))
            for cols in islice(combinations(ordered, count), limit)
        ]
        while active:
            again = []
            for cols, iterator in active:
                options = next(iterator, None)
                if options is not None:
                    values, distances = zip(*options)
                    cost = sum(d * costs.get(f, 1.0) for f, d in zip(cols, distances))
                    edits = dict(zip(cols, values))
                    ordered_edits = {f: edits[f] for f in choices if f in edits}
                    yield ordered_edits, sum(distances), cost
                    again.append((cols, iterator))
                    limit -= 1
                    if not limit:
                        return
            active = again
