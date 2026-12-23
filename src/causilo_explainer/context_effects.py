"""Measure how retained context examples contribute to a query prediction."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from numbers import Integral

import numpy as np
import pandas as pd

from ._prediction import PredictionRun, PredictionTarget
from ._result import AnalysisResult
from .shapley import estimators


@dataclass(frozen=True)
class ContextEffects(AnalysisResult):
    prediction: float
    class_label: object
    removals: pd.DataFrame
    method: str = "explicit"
    n_context_rows: int = 0
    n_rows_checked: int = 0
    n_invalid_rows: int = 0
    n_groups: int = 0
    n_invalid_groups: int = 0
    search_complete: bool = False
    random_state: int | None = None

    @property
    def changes(self) -> pd.Series:
        return self.removals.set_index("context_position")["change"]

    def to_dataframe(self) -> pd.DataFrame:
        return self.removals.copy()


@dataclass(frozen=True)
class ContextContributions(AnalysisResult):
    prediction: float
    baseline: float
    class_label: object
    contributions: pd.Series
    standard_errors: pd.Series | None
    reference_positions: tuple[int, ...]
    n_evaluations: int

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "context_position": self.contributions.index,
                "contribution": self.contributions.to_numpy(),
                "standard_error": None
                if self.standard_errors is None
                else self.standard_errors.to_numpy(),
            }
        )


@dataclass(frozen=True)
class RemovalPlan:
    positions: tuple[int, ...]
    top_k: int | None
    limit: int
    seed: int


def removal_plan(target, row_positions, top_k, max_evaluations, random_state) -> RemovalPlan:
    selected = tuple(target.context_positions)
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer.")
    for name, value in (("top_k", top_k), ("max_evaluations", max_evaluations)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")
    if row_positions is not None:
        if top_k is not None:
            raise ValueError("Supply row_positions or top_k, not both.")
        positions = tuple(row_positions)
        _validate_positions(positions, selected)
        if not positions or (max_evaluations is not None and len(positions) > max_evaluations):
            raise ValueError("Supply at least one row and stay within max_evaluations.")
        return RemovalPlan(positions, None, len(positions), 0)
    limit = min(len(selected), max_evaluations or max(32, top_k or 0))
    if top_k is None and len(selected) <= min(8, limit):
        return RemovalPlan(selected, None, limit, 0)
    count = min(len(selected), top_k or min(8, limit))
    if count > limit:
        raise ValueError("Increase max_evaluations to cover top_k.")
    return RemovalPlan(selected, count, limit, int(random_state))


def _screen(target: PredictionTarget, plan: RemovalPlan) -> tuple[list[int], int, int]:
    """Bisect promising blocks, reserving some individual checks for random exploration."""
    assert plan.top_k is not None
    rng = np.random.default_rng(plan.seed)
    order = [int(p) for p in rng.permutation(plan.positions)]
    # Reserve at least a third of the budget (and always top_k) for singletons.
    budget = min(plan.limit - plan.top_k, 2 * plan.limit // 3)
    # When a quarter of the population already fits, spend every slot on an
    # individual removal. Block effects can cancel or amplify one another.
    if budget < 4 or len(order) <= 4 * plan.limit:
        return order[: plan.limit], 0, 0

    groups = 0
    failed = 0
    queue: list[tuple[float, int, list[int]]] = []
    finished: list[tuple[float, int, list[int]]] = []

    def screen(group: list[int]) -> None:
        nonlocal groups, failed
        removed = set(group)
        groups += 1
        try:
            score = target.score_context([p for p in plan.positions if p not in removed])
            priority = abs(score - target.prediction) / len(group) ** 0.5
        except ValueError:
            failed += 1
            priority = 0.0
        item = (-priority, groups, group)
        if len(group) >= 4:
            heappush(queue, item)
        else:
            finished.append(item)

    for i in range(4):
        screen(order[i::4])
    while queue and groups + 2 <= budget:
        _, _, parent = heappop(queue)
        mid = len(parent) // 2
        screen(parent[:mid])
        screen(parent[mid:])
    ranked = [p for _, _, block in sorted(queue + finished) for p in block]
    count = plan.limit - groups
    n_explore = count // 5
    candidates = ranked[: count - n_explore]
    if n_explore:
        candidates.extend(
            int(p) for p in rng.choice(ranked[len(candidates) :], n_explore, replace=False)
        )
    return candidates, groups, failed


@dataclass
class RemovalCache:
    """Store individual scores and completed bounded searches for one scalar target."""

    rows: dict[int, tuple[float, float, str | None]] = field(default_factory=dict)
    searches: dict[RemovalPlan, ContextEffects] = field(default_factory=dict)

    def remaining(self, plan: RemovalPlan) -> int:
        if plan in self.searches:
            return 0
        if plan.limit < len(plan.positions):
            return plan.limit
        return sum(p not in self.rows for p in plan.positions)

    def evaluate(self, target: PredictionTarget, plan: RemovalPlan) -> ContextEffects:
        if plan in self.searches:
            target.run.usage.cache_hits += 1
            return self.searches[plan]
        target.run.ensure_context()
        selected = tuple(target.context_positions)
        positions = list(plan.positions)
        groups = failed = 0
        if plan.limit < len(positions):
            positions, groups, failed = _screen(target, plan)
        for position in positions:
            if position in self.rows:
                target.run.usage.cache_hits += 1
                continue
            try:
                score = target.score_context([p for p in selected if p != position])
            except ValueError as error:
                self.rows[position] = (np.nan, np.nan, str(error))
            else:
                self.rows[position] = (score, score - target.prediction, None)
        table = pd.DataFrame(
            [(p, *self.rows[p]) for p in positions],
            columns=["context_position", "prediction", "change", "error"],
        )
        if plan.top_k is not None:
            table = (
                table.assign(impact=table.change.abs())
                .sort_values(["impact", "context_position"], ascending=[False, True])
                .head(plan.top_k)
                .drop(columns="impact")
                .reset_index(drop=True)
            )
        result = ContextEffects(
            target.prediction,
            target.class_label,
            table,
            method="explicit" if plan.top_k is None else "ranked",
            n_context_rows=len(selected),
            n_rows_checked=len(positions),
            n_invalid_rows=sum(self.rows[p][2] is not None for p in positions),
            n_groups=groups,
            n_invalid_groups=failed,
            search_complete=len(positions) == len(selected),
            random_state=plan.seed if plan.limit < len(selected) and plan.top_k is not None else None,
        )
        if plan.top_k is not None:
            self.searches[plan] = result
        return result


def context_effects(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label=None,
    row_positions: Sequence[int] | None = None,
) -> ContextEffects:
    """Remove one selected row at a time and score the remaining context."""
    target = PredictionTarget.select(run, query_position, class_label)
    positions = target.context_positions if row_positions is None else row_positions
    return RemovalCache().evaluate(target, removal_plan(target, positions, None, None, 0))


def contribution_plan(target, reference_positions, n_permutations, random_state):
    if reference_positions is None:
        raise ValueError("Supply reference_positions for context_contributions.")
    selected = tuple(target.context_positions)
    reference = tuple(reference_positions)
    _validate_positions(reference, selected)
    fixed = set(reference)
    players = tuple(row for row in selected if row not in fixed)
    if not reference or not players:
        raise ValueError("Provide a nonempty reference and leave at least one row to attribute.")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer.")
    width = len(players)
    bound = (1 << width) - 1
    if n_permutations is None:
        if width > 10:
            raise ValueError("Set n_permutations for more than ten non-reference rows.")
    else:
        if (
            isinstance(n_permutations, bool)
            or not isinstance(n_permutations, Integral)
            or n_permutations < 2
        ):
            raise ValueError("n_permutations must be an integer of at least two.")
        bound = min(bound, 1 + int(n_permutations) * (width - 1))
    return selected, reference, players, bound


def context_contributions(
    run: PredictionRun,
    *,
    reference_positions: Sequence[int],
    query_position: int | None = None,
    class_label=None,
    n_permutations: int | None = None,
    random_state: int = 0,
) -> ContextContributions:
    """Attribute selected rows above a nonempty subset held in every coalition.

    Enumerate subsets for up to ten non-reference rows by default. Set
    n_permutations to estimate contributions by sampling permutations.
    """
    target = PredictionTarget.select(run, query_position, class_label)
    selected, reference, players, _ = contribution_plan(
        target, reference_positions, n_permutations, random_state
    )
    width = len(players)
    full = (1 << width) - 1
    orders = None
    masks: Sequence[int]
    if n_permutations is None:
        masks = range(full + 1)
    else:
        rng = np.random.default_rng(random_state)
        orders = np.stack([rng.permutation(width) for _ in range(n_permutations)])
        masks = sorted({0, *(after for _, _, after in estimators.paths(orders))})

    run.ensure_context()
    scores = {full: np.array([target.prediction])}
    for mask in masks:
        if mask == full:
            continue
        included = set(reference)
        included.update(row for i, row in enumerate(players) if mask & (1 << i))
        scores[mask] = np.array([target.score_context([row for row in selected if row in included])])
    errors = None
    if orders is None:
        values = estimators.exact(scores, width)
    else:
        values, errors = estimators.permutation(scores, orders)
    return ContextContributions(
        target.prediction,
        float(scores[0][0]),
        target.class_label,
        pd.Series(values[:, 0], index=players, name="contribution"),
        None if errors is None else pd.Series(errors[:, 0], index=players, name="standard_error"),
        reference,
        len(scores) - 1,
    )


def _validate_positions(positions, selected):
    known = set(selected)
    if any(
        isinstance(row, bool) or not isinstance(row, Integral) or row not in known for row in positions
    ):
        raise ValueError("Use row positions from the query's selected context.")
    if len(set(positions)) != len(positions):
        raise ValueError("Context positions must be unique.")
