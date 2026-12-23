"""The captured Causilo outputs and a scalar target within them."""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from time import perf_counter
from typing import TypeAlias

import numpy as np
import pandas as pd

Scores: TypeAlias = pd.Series | pd.DataFrame
Predict = Callable[[pd.DataFrame], Scores]
Refit = Callable[[pd.DataFrame, pd.Series], Predict]
CONTEXT_REQUIRED = (
    "This operation needs the original training rows. "
    "Use fit(..., retain_for_analysis=True) or create Explainer(model, X_train, y_train) before calling explain()."
)


def numeric_scores(result: pd.Series, index: pd.Index) -> np.ndarray:
    if not isinstance(result, pd.Series) or not result.index.equals(index):
        raise ValueError("Expected a Series aligned with the masked queries.")
    if result.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric regression predictions.")
    values = result.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite predictions, including the baseline.")
    return values


@dataclass
class Usage:
    prediction_calls: int = 0
    rows_scored: int = 0
    subset_fits: int = 0
    cache_hits: int = 0
    model_seconds: float = 0.0

    def measure(self, predict: Predict) -> Predict:
        def measured(rows: pd.DataFrame) -> Scores:
            start = perf_counter()
            try:
                result = predict(rows)
                self.prediction_calls += 1
                self.rows_scored += len(rows)
                return result
            finally:
                self.model_seconds += perf_counter() - start

        return measured


@dataclass(frozen=True)
class PredictionRun:
    """One query table, one fitted model and a single shared context."""

    queries: pd.DataFrame
    predictions: pd.Series
    predict: Predict = field(repr=False)
    probabilities: pd.DataFrame | None = None
    context: tuple[pd.DataFrame, pd.Series] | None = field(default=None, repr=False)
    refit: Refit | None = field(default=None, repr=False)

    usage: Usage = field(default_factory=Usage, compare=False)
    active_positions: tuple[int, ...] | None = None
    context_error: str | None = None

    @property
    def context_positions(self) -> Sequence[int]:
        if self.active_positions is not None:
            return self.active_positions
        if self.context is None:
            return range(0)
        return range(len(self.context[0]))

    def scores(self, class_label: Hashable | None) -> pd.Series:
        if self.probabilities is None:
            if class_label is not None:
                raise ValueError("class_label is only available for classification.")
            return self.predictions
        if class_label is None:
            raise ValueError("Supply class_label to compare the same probability across queries.")
        if class_label not in self.probabilities.columns:
            raise ValueError(f"Unknown class label {class_label!r}.")
        return self.probabilities[class_label]


@dataclass(frozen=True)
class PredictionTarget:
    """One regression output or class probability, indexed by query position."""

    run: PredictionRun
    position: int
    class_label: Hashable | None
    prediction: float

    @classmethod
    def select(cls, run, query_position, class_label):
        if query_position is None and len(run.predictions) == 1:
            query_position = 0
        if (
            isinstance(query_position, bool)
            or not isinstance(query_position, Integral)
            or not 0 <= query_position < len(run.predictions)
        ):
            raise ValueError("Choose a valid query_position (required for multiple queries).")
        if run.probabilities is not None and class_label is None:
            class_label = run.predictions.iloc[query_position]
        recorded = run.scores(class_label).iloc[query_position]
        return cls(run, query_position, class_label, float(recorded))

    @property
    def query(self) -> pd.DataFrame:
        return self.run.queries.iloc[[self.position]]

    @property
    def context_positions(self) -> Sequence[int]:
        if self.run.context_error:
            raise ValueError(self.run.context_error)
        if self.run.context is None:
            raise ValueError(CONTEXT_REQUIRED)
        return self.run.context_positions

    def scores(self, rows: pd.DataFrame) -> np.ndarray:
        return self._scores(self.run.predict(rows), rows.index)

    def score_context(self, positions: Sequence[int]) -> float:
        if self.run.context is None or self.run.refit is None:
            raise ValueError(CONTEXT_REQUIRED)
        if not positions:
            raise ValueError("The context would be empty.")
        features, labels = self.run.context
        indices = list(positions)
        if self.run.active_positions is not None:
            indices = features.index.get_indexer(indices).tolist()
        labels = labels.iloc[indices]
        if self.run.probabilities is not None and labels.nunique() < 2:
            raise ValueError("The context would have fewer than two classes.")
        predict = self.run.refit(features.iloc[indices], labels)
        rows = self.run.queries
        return float(self._scores(predict(rows), rows.index)[self.position])

    def _scores(self, output: Scores, index: pd.Index) -> np.ndarray:
        if isinstance(output, pd.DataFrame):
            # A leave-one-out subset may no longer contain the selected class.
            if self.class_label not in output.columns:
                return np.zeros(len(index))
            output = output[self.class_label]
        return numeric_scores(output, index)
