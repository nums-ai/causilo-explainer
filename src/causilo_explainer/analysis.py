"""Explore a retained prediction one question at a time."""

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict
from itertools import islice
from typing import Literal, cast

import pandas as pd

from ._prediction import PredictionRun, PredictionTarget
from ._replay import score_edits
from .context_effects import (
    ContextContributions,
    ContextEffects,
    _validate_positions,
    context_contributions,
    context_effects,
)
from .counterfactuals import Counterfactual, Counterfactuals, _search
from .dashboard import PredictionDashboard, _comparison, _view
from .feature_effects import (
    FeatureContributions,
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


class PredictionAnalysis:
    """Explore fixed-context predictions returned by Explainer.explain()."""

    def __init__(self, selected, explainer, labels, *, run=None, class_label=None):
        self._target = selected
        self._run = run if selected is None else selected.run
        self._class_label = class_label if selected is None else selected.class_label
        self._explainer = explainer
        self._labels = dict(labels or {})
        self._comparisons = {}
        self._attribution = None
        self._curves = {}
        self._scores = {}
        self._removals = None
        self._search = None
        self._scenarios = None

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

    def _view(self, **parts):
        if self._target is None:
            parts.update(run=self._run, class_label=self._class_label)
        return _view(self._target, self._labels, **parts)

    def _compare(self, key, result):
        panel = _comparison(result, self._labels)
        self._comparisons[key] = panel
        return self._view(comparisons=[panel], result=result)

    def feature_effects(self) -> PredictionDashboard[FeatureContributions]:
        """Compute feature attribution once. Use feature_response for input edits."""
        if self._attribution is None:
            self._attribution = feature_contributions(
                self._selected.run,
                explainer=self._explainer,
                **self._settings,
            )
        else:
            self._run.usage.cache_hits += 1
        return self._view(attribution=self._attribution, result=deepcopy(self._attribution))

    def feature_response(
        self,
        feature: Hashable | Mapping[Hashable, Iterable],
        values: Iterable | None = None,
        *,
        max_evaluations: int = 10_000,
    ) -> PredictionDashboard[pd.DataFrame | PartialDependence]:
        """Sweep a feature or an explicit grid of one or two features.

        One row and one feature return a curve. Across rows or on a joint
        grid, read .result.average and .result.individual. The budget counts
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
            return self._compare(tuple(grid), result)

        selected = self._selected
        if len(grid) == 1:
            name, axis = next(iter(grid.items()))
            if isinstance(axis, (str, bytes, Mapping, set)) or not isinstance(axis, Iterable):
                raise ValueError("Supply an ordered iterable of values.")
            points = list(islice(axis, limit + 1))
            if len(points) > limit:
                raise ValueError("Grid exceeds max_evaluations.")
            curve = _response(selected, name, points, cache=self._scores)
            self._curves[name] = curve
            return self._view(curves={name: curve}, result=curve.copy())

        columns, edits = _grid(self._run, grid, limit)
        scores = score_edits(selected, edits, self._scores)
        frame = pd.DataFrame([scores], index=selected.query.index, columns=columns)
        result = PartialDependence(
            frame, frame.mean(axis=0), self._class_label, selected.run.context_positions
        )
        return self._compare(tuple(grid), result)

    def what_if(
        self,
        scenarios: Mapping[Hashable, object],
        *,
        max_evaluations: int = 10_000,
        validate_edit: Callable[[pd.DataFrame], pd.Series] | None = None,
    ) -> PredictionDashboard[WhatIf]:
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
            return self._compare("scenarios", comparison)
        result = _selected_what_if(self._selected, edits, max_evaluations, validate_edit, self._scores)
        self._scenarios = result
        return self._view(scenarios=result, result=deepcopy(result))

    def context_effects(
        self, row_positions: Sequence[int] | None = None
    ) -> PredictionDashboard[ContextEffects]:
        """Remove selected rows individually. Default to the first eight for bounded replay."""
        selected = self._selected
        positions = tuple(selected.context_positions[:8] if row_positions is None else row_positions)
        _validate_positions(positions, selected.context_positions)
        known = set() if self._removals is None else set(self._removals.context_position)
        missing = [p for p in positions if p not in known]
        self._run.usage.cache_hits += len(positions) - len(missing)
        if missing or self._removals is None:
            new = context_effects(selected.run, row_positions=missing, **self._settings).removals
            self._removals = pd.concat([self._removals, new], ignore_index=True)
        rows = self._removals.set_index("context_position").loc[list(positions)].reset_index()
        result = ContextEffects(self.prediction, selected.class_label, rows)
        return self._view(removals=rows, result=result)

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
        return context_contributions(
            self._selected.run,
            reference_positions=reference_positions,
            n_permutations=n_permutations,
            random_state=random_state,
            **self._settings,
        )

    def counterfactuals(
        self,
        *,
        target: float,
        allowed_values: Mapping[Hashable, Iterable] | None = None,
        features: Sequence[Hashable] | None = None,
        direction: Literal["at_least", "at_most"] = "at_most",
        max_evaluations: int = 1024,
        top_k: int = 5,
    ) -> PredictionDashboard[Counterfactuals]:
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
        self._search = (target, direction, top_k, result, trace)
        return self._view(search=self._search, result=deepcopy(result))

    def dashboard(self) -> PredictionDashboard[None]:
        """Snapshot completed analyses, using the latest grid per feature and latest search."""
        return self._view(
            comparisons=list(self._comparisons.values()),
            attribution=self._attribution,
            curves=self._curves,
            removals=self._removals,
            scenarios=self._scenarios,
            search=self._search,
        )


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
    attribution = session.feature_effects().result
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
