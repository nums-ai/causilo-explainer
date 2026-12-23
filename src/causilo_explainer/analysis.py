"""Explore a retained prediction one question at a time."""

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from functools import cached_property
from itertools import islice
from typing import Literal, TypeVar, cast

import pandas as pd

from ._prediction import PredictionRun, PredictionTarget
from ._replay import score_edits
from ._result import AnalysisResult, Exportable, portable
from .context_effects import (
    ContextContributions,
    ContextEffects,
    _validate_positions,
    context_contributions,
    context_effects,
)
from .counterfactuals import Counterfactual, Counterfactuals, _search
from .dashboard import PlotInfo, PredictionDashboard, render
from .feature_effects import (
    FeatureEffects,
    FeatureResponse,
    _default_grid,
    _response,
    _response_grids,
    feature_contributions,
)
from .responses import (
    PartialDependence,
    WhatIf,
    _budget,
    _grid,
    _selected_what_if,
    partial_dependence,
    what_if,
)
from .shapley import FeatureShapley


def analyze(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
    feature_labels: Mapping[Hashable, str] | None = None,
) -> "PredictionAnalysis":
    """Explore one retained prediction or compare all rows without new inference.

    For multiple classification queries choose a common class_label.
    Use .row(position) to focus attribution or search on a single query.
    """
    if query_position is not None or len(run.predictions) <= 1:
        selected = PredictionTarget.select(run, query_position, class_label)
        return PredictionAnalysis(selected, explainer, feature_labels)
    if class_label is not None:
        run.scores(class_label)
    return PredictionAnalysis(None, explainer, feature_labels, run=run, class_label=class_label)


T = TypeVar("T", bound=AnalysisResult)


class PredictionAnalysis(Exportable):
    """Explore fixed-context predictions returned by Explainer.analyze()."""

    def __init__(self, selected, explainer, labels, *, run=None, class_label=None) -> None:
        self._target = selected
        self._run = run if selected is None else selected.run
        self._class_label = class_label if selected is None else selected.class_label
        self._explainer = explainer
        self._labels = dict(labels or {})
        self._results: dict[str | tuple, AnalysisResult] = {}
        self._scores: dict = {}
        self._removals: pd.DataFrame | None = None

    def usage(self) -> dict[str, int | float]:
        """Return cumulative model work across this session and its row views."""
        return asdict(self._run.usage)

    def _visible(self, values):
        if self._target is not None:
            values = values.iloc[[self._target.position]]
        return values.copy()

    @property
    def predictions(self) -> pd.Series:
        """Predicted class labels or regression means in query order."""
        return self._visible(self._run.predictions)

    @property
    def probabilities(self) -> pd.DataFrame | None:
        """Probabilities in fitted class order, or None for regression."""
        values = self._run.probabilities
        return None if values is None else self._visible(values)

    def row(self, position: int, *, class_label: Hashable | None = None) -> "PredictionAnalysis":
        """Focus on a query without another prediction.

        Parameters
        ----------
        position
            Zero-based position in the original run, independent of index labels.
        class_label
            Override the shared class. With no selection, use the predicted class.

        Returns
        -------
        PredictionAnalysis
            Independent session with an empty cache. No inference runs here.

        Raises
        ------
        ValueError
            For a position outside the retained query table.
        """
        if position is None:
            raise ValueError("Choose a valid query_position.")
        return analyze(
            self._run,
            query_position=position,
            class_label=self._class_label if class_label is None else class_label,
            explainer=self._explainer,
            feature_labels=self._labels,
        )

    @property
    def _selected(self) -> PredictionTarget:
        if self._target is None:
            raise ValueError("Choose one prediction with .row(position) or query_position.")
        return self._target

    @property
    def _settings(self):
        return dict(query_position=self._selected.position, class_label=self._class_label)

    @property
    def class_label(self) -> Hashable | None:
        """The class being explained, or None for regression."""
        return self._class_label

    @property
    def scores(self) -> pd.Series:
        """Original predictions or selected class probabilities in query order."""
        return self._visible(self._run.scores(self._class_label))

    @property
    def prediction(self) -> float:
        return self._selected.prediction

    @cached_property
    def _plot_info(self) -> PlotInfo:
        current = {}
        if self._target is not None:
            query = self._target.query
            current = {name: query[name].iat[0] for name in query.columns}
        scores = self.scores
        return PlotInfo(
            current,
            self._labels,
            tuple(scores),
            tuple(scores.index),
            self.class_label,
            self._target is not None,
        )

    def _record(self, key: str | tuple, result: T) -> T:
        self._results[key] = result
        return replace(deepcopy(result), _info=self._plot_info)

    def to_dict(self) -> dict:
        """Export predictions and completed work in this view without running inference."""
        output = {
            "predictions": portable(self.predictions),
            "probabilities": portable(self.probabilities),
            "class_label": portable(self.class_label),
            "usage": self.usage(),
        }
        if self._target is not None:
            output.update(query_position=int(self._target.position), prediction=self.prediction)
        for key, result in self._results.items():
            if isinstance(key, tuple):
                output.setdefault("feature_responses", []).append(result.to_dict())
            else:
                output[key] = result.to_dict()
        return output

    def feature_effects(self) -> FeatureEffects:
        """Compute feature attribution once. Use feature_response for input edits."""
        if "feature_effects" in self._results:
            self._run.usage.cache_hits += 1
            result = cast(FeatureEffects, self._results["feature_effects"])
        else:
            result = feature_contributions(
                self._selected.run, explainer=self._explainer, **self._settings
            )
        return self._record("feature_effects", result)

    def feature_response(
        self,
        feature: Hashable | Mapping[Hashable, Iterable],
        values: Iterable | None = None,
        *,
        max_evaluations: int = 10_000,
    ) -> FeatureResponse | PartialDependence:
        """Sweep a feature or an explicit grid of one or two features.

        One row and one feature return a curve. Across rows or on a joint
        grid, read .average and .individual. The budget counts
        rows times grid points.
        """
        limit = _budget(max_evaluations)
        if isinstance(feature, Mapping):
            if values is not None:
                raise ValueError("Specify values inside the grid only.")
            grid = dict(feature)
        else:
            if values is None:
                if self._target is None:
                    queries = self._run.queries
                    if feature not in queries.columns:
                        raise ValueError(f"Unknown feature {feature!r}.")
                    values = _default_grid(queries[feature], pd.NA)
                else:
                    values = _response_grids(self._selected, None, [feature])[feature]
                if not values:
                    raise ValueError(f"Supply explicit values for feature {feature!r}.")
            grid = {feature: values}

        if self._target is None:
            result = partial_dependence(
                self._run, grid, class_label=self._class_label, max_evaluations=limit
            )
            return self._record(tuple(grid), result)

        selected = self._selected
        if len(grid) == 1:
            name, axis = next(iter(grid.items()))
            if isinstance(axis, (str, bytes, Mapping, set)) or not isinstance(axis, Iterable):
                raise ValueError("Supply an ordered iterable of values.")
            points = list(islice(axis, limit + 1))
            if len(points) > limit:
                raise ValueError("Grid exceeds max_evaluations.")
            curve = _response(selected, name, points, cache=self._scores)
            response = FeatureResponse(
                name, selected.prediction, self.class_label, curve.value, curve.prediction, curve.change
            )
            return self._record((name,), response)

        columns, edits = _grid(self._run, grid, limit)
        scores = score_edits(selected, edits, self._scores)
        frame = pd.DataFrame([scores], index=selected.query.index, columns=columns)
        result = PartialDependence(
            frame, frame.mean(axis=0), self._class_label, selected.run.context_positions
        )
        return self._record(tuple(grid), result)

    def what_if(
        self,
        scenarios: Mapping[Hashable, object],
        *,
        max_evaluations: int = 10_000,
        validate_edit: Callable[[pd.DataFrame], pd.Series] | None = None,
    ) -> WhatIf:
        """Apply one edit mapping or compare named scenarios across selected rows."""
        if not isinstance(scenarios, Mapping) or not scenarios:
            raise ValueError("Supply edits or named scenarios.")
        nested = [isinstance(v, Mapping) for v in scenarios.values()]
        if any(nested) and not all(nested):
            raise ValueError("Do not mix direct edits and named scenarios.")
        # The shared scenario validator checks each name and feature edit.
        edits = (
            cast(Mapping[str, Mapping[Hashable, object]], scenarios)
            if all(nested)
            else {"edited": scenarios}
        )
        if self._target is None:
            comparison = what_if(
                self._run,
                edits,
                class_label=self._class_label,
                max_evaluations=max_evaluations,
                validate_edit=validate_edit,
            )
            return self._record("what_if", comparison)
        result = _selected_what_if(self._selected, edits, max_evaluations, validate_edit, self._scores)
        return self._record("what_if", result)

    def context_effects(self, row_positions: Sequence[int] | None = None) -> ContextEffects:
        """Remove selected rows individually. Default to the first eight for bounded replay."""
        selected = self._selected
        positions = tuple(selected.context_positions[:8] if row_positions is None else row_positions)
        _validate_positions(positions, selected.context_positions)
        known: set[int] = set() if self._removals is None else set(self._removals.context_position)
        missing = [p for p in positions if p not in known]
        self._run.usage.cache_hits += len(positions) - len(missing)
        if missing or self._removals is None:
            new = context_effects(selected.run, row_positions=missing, **self._settings).removals
            self._removals = pd.concat([self._removals, new], ignore_index=True)
        rows = self._removals.set_index("context_position").loc[list(positions)].reset_index()
        result = ContextEffects(self.prediction, selected.class_label, rows)
        self._results["context_effects"] = replace(result, removals=self._removals)
        return replace(result, _info=self._plot_info)

    def context_contributions(
        self,
        *,
        reference_positions: Sequence[int],
        n_permutations: int | None = None,
        random_state: int = 0,
    ) -> ContextContributions:
        """Attribute the change from a fixed reference subset using context Shapley.

        Keep at least one reference row (two classes for classification).
        Exact enumeration supports up to ten additional rows. Supply
        n_permutations to sample orders for larger contexts.
        """
        result = context_contributions(
            self._selected.run,
            reference_positions=reference_positions,
            n_permutations=n_permutations,
            random_state=random_state,
            **self._settings,
        )

        return self._record("context_contributions", result)

    def counterfactuals(
        self,
        *,
        target: float,
        allowed_values: Mapping[Hashable, Iterable] | None = None,
        features: Sequence[Hashable] | None = None,
        direction: Literal["at_least", "at_most"] = "at_most",
        max_evaluations: int = 1024,
        top_k: int = 5,
    ) -> Counterfactuals:
        """Search explicit allowed_values or infer a bounded grid from context for features."""
        selected = self._selected
        if (features is None) == (allowed_values is None):
            raise ValueError("Supply exactly one of features or allowed_values.")
        if isinstance(features, Mapping):
            raise ValueError("Pass explicit grids as allowed_values.")
        if features is not None:
            allowed_values = _response_grids(selected, None, features)
        trace: list[Counterfactual] = []
        result = _search(
            self._selected,
            target,
            direction,
            allowed_values,
            max_evaluations,
            top_k,
            cache=self._scores,
            trace=trace,
        )
        trace.sort(key=lambda item: (len(item.changes), item.distance))
        return self._record("counterfactuals", replace(result, _trace=tuple(trace)))

    def dashboard(self, *, context_labels: Mapping[int, str] | None = None) -> PredictionDashboard[None]:
        """Render completed analyses. Optional public labels identify removed training rows."""
        return render(self._plot_info, self._results.values(), context_labels=context_labels)


def prediction_dashboard(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    features: Mapping[Hashable, Iterable] | Sequence[Hashable] | None = None,
    row_positions: Sequence[int] | None = None,
    target: float | None = None,
    direction: Literal["at_least", "at_most"] = "at_most",
    allowed_values: Mapping[Hashable, Iterable] | None = None,
    max_evaluations: int = 1024,
    explainer: FeatureShapley | None = None,
    feature_labels: Mapping[Hashable, str] | None = None,
) -> PredictionDashboard[None]:
    """Build a dashboard for a single regression output or class probability.

    By default, evaluate removal of the first eight selected rows. Supply
    both target and allowed_values to include a counterfactual search.
    """
    if (target is None) != (allowed_values is None):
        raise ValueError("Supply both target and allowed_values for counterfactual search.")
    if query_position is None and len(run.predictions) > 1:
        raise ValueError("Choose query_position for a single prediction dashboard.")
    session = analyze(
        run,
        query_position=query_position,
        class_label=class_label,
        explainer=explainer,
        feature_labels=feature_labels,
    )
    attribution = session.feature_effects()
    for name, values in _response_grids(session._selected, attribution, features).items():
        session.feature_response(name, values)
    session.context_effects(row_positions)
    if target is not None and allowed_values is not None:
        session.counterfactuals(
            target=target,
            direction=direction,
            allowed_values=allowed_values,
            max_evaluations=max_evaluations,
        )
    return session.dashboard()
