"""Research-only training-row Shapley. Excluded from the installed package."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from causilo_explainer._prediction import PredictionRun, PredictionTarget
from causilo_explainer._result import Exportable
from causilo_explainer.context_sensitivity import _validate_positions
from causilo_explainer.shapley import estimators


@dataclass(frozen=True)
class ContextContributions(Exportable):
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
