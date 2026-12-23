"""Measure score stability under individual training-row removals."""

from dataclasses import dataclass, field
from heapq import heappop, heappush
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ._prediction import PredictionTarget
from ._result import AnalysisResult


@dataclass(frozen=True)
class ContextSensitivity(AnalysisResult):
    prediction: float
    class_label: object
    removals: pd.DataFrame
    prediction_range: tuple[float, float] | None
    max_abs_change: float | None
    most_influential_position: int | None
    threshold: float | None
    threshold_crossings: int | None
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
class RemovalPlan:
    positions: tuple[int, ...]
    top_k: int | None
    limit: int
    seed: int
    method: str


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
        return RemovalPlan(positions, None, len(positions), 0, "explicit")
    limit = min(len(selected), max_evaluations or max(32, top_k or 0))
    if top_k is None:
        if limit == len(selected):
            return RemovalPlan(selected, None, limit, 0, "exhaustive")
        sampled = np.random.default_rng(random_state).choice(selected, limit, replace=False)
        return RemovalPlan(tuple(sorted(map(int, sampled))), None, limit, int(random_state), "sample")
    count = min(len(selected), top_k)
    if count > limit:
        raise ValueError("Increase max_evaluations to cover top_k.")
    return RemovalPlan(selected, count, limit, int(random_state), "ranked")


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
    searches: dict[RemovalPlan, tuple[list[int], int, int]] = field(default_factory=dict)

    def remaining(self, plan: RemovalPlan) -> int:
        if plan in self.searches:
            return sum(p not in self.rows for p in self.searches[plan][0])
        if plan.limit < len(plan.positions):
            return plan.limit
        return sum(p not in self.rows for p in plan.positions)

    def evaluate(
        self, target: PredictionTarget, plan: RemovalPlan, threshold: float | None = None
    ) -> ContextSensitivity:
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, Real)
                or not np.isfinite(float(threshold))
            ):
                raise ValueError("threshold must be a finite number.")
            threshold = float(threshold)
            if target.run.probabilities is not None and not 0 <= threshold <= 1:
                raise ValueError("A probability threshold must be in [0, 1].")
        target.run.ensure_context()
        selected = tuple(target.context_positions)
        positions = list(plan.positions)
        groups = failed = 0
        if plan.limit < len(positions):
            if plan not in self.searches:
                self.searches[plan] = _screen(target, plan)
            positions, groups, failed = self.searches[plan]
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
        # Summarize every valid singleton before limiting the displayed ranking.
        valid = table[table.error.isna()]
        bounds = magnitude = strongest = crossings = None
        if not valid.empty:
            predictions = valid.prediction
            bounds = (float(predictions.min()), float(predictions.max()))
            magnitude = float(valid.change.abs().max())
            if magnitude > 0:
                strongest = int(valid.loc[valid.change.abs() == magnitude, "context_position"].min())
        if threshold is not None:
            crossed = (table.prediction >= threshold) != (target.prediction >= threshold)
            table["crossed_threshold"] = crossed.astype("boolean").mask(table.error.notna())
            if not valid.empty:
                crossings = int(table.crossed_threshold.sum())
        if plan.top_k is not None:
            table = (
                table.assign(impact=table.change.abs())
                .sort_values(["impact", "context_position"], ascending=[False, True])
                .head(plan.top_k)
                .drop(columns="impact")
                .reset_index(drop=True)
            )
        return ContextSensitivity(
            target.prediction,
            target.class_label,
            table,
            prediction_range=bounds,
            max_abs_change=magnitude,
            most_influential_position=strongest,
            threshold=threshold,
            threshold_crossings=crossings,
            method=plan.method,
            n_context_rows=len(selected),
            n_rows_checked=len(positions),
            n_invalid_rows=sum(self.rows[p][2] is not None for p in positions),
            n_groups=groups,
            n_invalid_groups=failed,
            search_complete=len(positions) == len(selected) and valid.shape[0] == len(selected),
            random_state=plan.seed if plan.limit < len(selected) and plan.method != "explicit" else None,
        )


def _validate_positions(positions, selected):
    known = set(selected)
    if any(
        isinstance(row, bool) or not isinstance(row, Integral) or row not in known for row in positions
    ):
        raise ValueError("Use row positions from the query's selected context.")
    if len(set(positions)) != len(positions):
        raise ValueError("Context positions must be unique.")
