"""Explore a retained prediction one question at a time."""

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from itertools import islice
from numbers import Integral
from typing import Literal, TypeVar, cast

import pandas as pd

from ._constraints import edit_domain
from ._prediction import PredictionRun, PredictionTarget
from ._replay import score_edits
from ._result import AnalysisResult, Exportable, portable
from .context_effects import (
    ContextContributions,
    ContextEffects,
    RemovalCache,
    context_contributions,
    contribution_plan,
    removal_plan,
)
from .counterfactuals import Counterfactuals, _search
from .dashboard import PlotInfo, PredictionDashboard, render
from .feature_effects import (
    FeatureEffects,
    FeatureReference,
    FeatureResponse,
    _default_grid,
    _response,
    _response_grids,
    attribution_settings,
    feature_contributions,
)
from .global_effects import (
    GlobalEffects,
    InteractionCache,
    Pair,
    aggregate,
    group_labels,
    pair_masks,
    sample_positions,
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
from .shapley.adaptive import Quality, plan


@dataclass
class _Cache:
    """Reuse model work across views while keeping their exports independent."""

    edits: dict[tuple, dict] = field(default_factory=dict)
    context_values: dict[tuple, ContextContributions] = field(default_factory=dict)
    removals: dict[tuple, RemovalCache] = field(default_factory=dict)
    features: dict[tuple, FeatureEffects] = field(default_factory=dict)
    interactions: InteractionCache = field(default_factory=InteractionCache)
    settings: tuple[FeatureShapley, FeatureReference] | None = None


def _cost(rows: int, calls: int, subsets: int = 0, checks: int = 0) -> dict[str, int]:
    return dict(
        rows_scored=int(rows), prediction_calls=int(calls), subset_fits=subsets, verification_fits=checks
    )


def _check_budget(cost: dict[str, int], limit: int | None) -> None:
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 0:
        raise ValueError("max_scored_rows must be a nonnegative integer.")
    if cost["rows_scored"] > limit:
        raise ValueError(
            f"Estimated upper bound of {cost['rows_scored']} rows exceeds max_scored_rows={limit}. "
            "Choose a smaller request or increase the budget."
        )


def analyze(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
    feature_labels: Mapping[Hashable, str] | None = None,
    cache: _Cache | None = None,
) -> "PredictionAnalysis":
    """Explore one retained prediction or compare all rows without new inference.

    For multiple classification queries choose a common class_label.
    Use .row(position) to focus attribution or search on a single query.
    """
    if cache is None and len(run.queries) > 1:
        run = replace(run, batch_scores={})
    if query_position is not None or len(run.predictions) <= 1:
        selected = PredictionTarget.select(run, query_position, class_label)
        return PredictionAnalysis(selected, explainer, feature_labels, cache=cache)
    if class_label is not None:
        run.scores(class_label)
    return PredictionAnalysis(
        None, explainer, feature_labels, run=run, class_label=class_label, cache=cache
    )


T = TypeVar("T", bound=AnalysisResult)


class PredictionAnalysis(Exportable):
    """Explore fixed-context predictions returned by Explainer.analyze()."""

    def __init__(self, selected, explainer, labels, *, run=None, class_label=None, cache=None) -> None:
        self._target = selected
        self._run = run if selected is None else selected.run
        self._class_label = class_label if selected is None else selected.class_label
        self._explainer = deepcopy(explainer) if cache is None else explainer
        self._labels = dict(labels or {})
        self._results: dict[str | tuple, AnalysisResult] = {}
        self._cache: _Cache = cache or _Cache()
        self._scores: dict = (
            {}
            if selected is None
            else self._cache.edits.setdefault((selected.position, self._class_label), {})
        )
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
            A fresh report sharing cached model work. No inference runs here.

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
            cache=self._cache,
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

    @property
    def _attribution(self) -> tuple[FeatureShapley, FeatureReference]:
        if self._cache.settings is None:
            self._cache.settings = attribution_settings(self._run, self._explainer)
        return self._cache.settings

    def _feature_cost(self, positions: Sequence[int], quality: Quality | None) -> dict[str, int]:
        if self._explainer is not None and quality is not None:
            raise ValueError("Choose a quality preset or explicit shapley settings.")
        work = plan(
            self._run.queries.shape[1],
            self._attribution[0],
            quality,
            self._run.probabilities is not None,
        )
        missing = sum((p, self._class_label, quality) not in self._cache.features for p in positions)
        # Reserve one full-batch retry per uncached query, even for one focused row.
        return _cost(missing * (work.rows + len(self._run.queries)), missing * (work.calls + 1))

    def estimate_cost(
        self,
        method: str,
        *,
        quality: Quality | None = None,
        max_evaluations: int | None = None,
        row_positions: Sequence[int] | None = None,
        top_k: int | None = None,
        random_state: int = 0,
        max_samples: int | None = 32,
        interactions: Sequence[Pair] | None = None,
        reference_positions: Sequence[int] | None = None,
        n_permutations: int | None = None,
    ) -> dict[str, int]:
        """Conservative upper bounds on extra work. Never runs inference."""
        if method != "global_effects" and (interactions is not None or max_samples != 32):
            raise ValueError("interactions and max_samples apply to global_effects only.")
        if method != "context_effects" and (row_positions is not None or top_k is not None):
            raise ValueError("row_positions and top_k apply to context_effects cost only.")
        if method != "context_contributions" and (
            reference_positions is not None or n_permutations is not None
        ):
            raise ValueError(
                "reference_positions and n_permutations apply to context_contributions only."
            )
        if method in {"feature_effects", "global_effects"} and max_evaluations is not None:
            raise ValueError("Use quality to estimate attribution cost.")
        if method == "feature_effects":
            return self._feature_cost([self._selected.position], quality)
        if method == "global_effects":
            positions, pairs = self._global_selection(max_samples, random_state, interactions)
            return self._global_cost(positions, pairs, quality)
        if quality is not None:
            raise ValueError("quality applies to feature attribution only.")
        if method in {"context_effects", "context_contributions"}:
            if method == "context_effects":
                request = removal_plan(
                    self._selected, row_positions, top_k, max_evaluations, random_state
                )
                fits = self._removal_cache.remaining(request)
            else:
                _, fits = self._context_key(
                    reference_positions, n_permutations, random_state, max_evaluations
                )
            check = self._run.context_check
            verify = int(check is not None and not check.passed)
            probes = min(4, len(self._selected.context_positions))
            rows = (fits + verify) * len(self._run.queries) + verify * 2 * probes
            return _cost(rows, fits + 3 * verify, fits, verify)
        if method in {"what_if", "feature_response", "counterfactuals"}:
            default = 1024 if method == "counterfactuals" else 10_000
            count = default if max_evaluations is None else _budget(max_evaluations)
            if method == "counterfactuals" and self._target is None:
                raise ValueError("Choose a single row for counterfactuals.")
            batch = len(self._run.queries)
            calls = count if self._target is not None else count // batch
            return _cost(calls * batch, calls)
        raise ValueError(f"Unknown analysis method {method!r}.")

    def _effect(self, position: int, quality: Quality | None) -> FeatureEffects:
        key = (position, self._class_label, quality)
        if key not in self._cache.features:
            self._cache.features[key] = feature_contributions(
                self._run,
                query_position=position,
                class_label=self._class_label,
                quality=quality,
                settings=self._attribution,
                mask_scores=self._cache.interactions.scores.setdefault(
                    (position, self._class_label), {}
                ),
            )
        else:
            self._run.usage.cache_hits += 1
        return self._cache.features[key]

    def feature_effects(
        self, *, quality: Quality | None = None, max_scored_rows: int | None = None
    ) -> FeatureEffects:
        """Attribute a score, optionally using a budgeted, paired estimator."""
        cost = self.estimate_cost("feature_effects", quality=quality)
        _check_budget(cost, max_scored_rows)
        return self._record("feature_effects", self._effect(self._selected.position, quality))

    def _global_selection(self, max_samples, random_state, interactions):
        self._run.scores(self._class_label)
        queries = self._run.queries
        positions = sample_positions(len(queries), self._target, max_samples, random_state)
        return positions, pair_masks(queries.columns, interactions)

    def _global_cost(self, positions, pairs, quality) -> dict[str, int]:
        cost = self._feature_cost(positions, quality)
        if (
            pairs
            and plan(
                self._run.queries.shape[1],
                self._attribution[0],
                quality,
                self._run.probabilities is not None,
            ).estimator
            != "exact"
        ):
            for pos in positions:
                rows, calls = self._cache.interactions.cost(
                    (pos, self._class_label), pairs, self._attribution[0], len(self._run.queries)
                )
                cost["rows_scored"] += rows
                cost["prediction_calls"] += calls
        return cost

    def global_effects(
        self,
        *,
        groupby: Hashable | pd.Series | None = None,
        quality: Quality | None = None,
        max_samples: int | None = 32,
        random_state: int = 0,
        interactions: Sequence[Pair] | None = None,
        max_scored_rows: int | None = None,
    ) -> GlobalEffects:
        """Compare signed and absolute effects across a sample of retained queries."""
        positions, pairs = self._global_selection(max_samples, random_state, interactions)
        queries = self._run.queries
        groups = group_labels(queries, groupby, positions)
        _check_budget(self._global_cost(positions, pairs, quality), max_scored_rows)
        contributions, contrasts = [], []
        for pos in positions:
            contributions.append(self._effect(pos, quality).contributions.to_numpy())
            if pairs:
                target = PredictionTarget.select(self._run, pos, self._class_label)
                contrasts.append(self._cache.interactions.evaluate(target, pairs, self._attribution[0]))
        result = aggregate(
            queries=queries,
            positions=positions,
            n_queries=len(queries) if self._target is None else 1,
            class_label=self._class_label,
            reference=self._attribution[1],
            quality=quality,
            random_state=random_state,
            groups=groups,
            contributions=contributions,
            pairs=pairs,
            contrasts=contrasts,
        )
        return self._record("global_effects", result)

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

    @property
    def _removal_cache(self) -> RemovalCache:
        key = (self._selected.position, self._class_label)
        return self._cache.removals.setdefault(key, RemovalCache())

    def context_effects(
        self,
        row_positions: Sequence[int] | None = None,
        *,
        top_k: int | None = None,
        max_evaluations: int | None = None,
        random_state: int = 0,
    ) -> ContextEffects:
        """Remove named rows or rank individual changes after bounded group screening."""
        request = removal_plan(self._selected, row_positions, top_k, max_evaluations, random_state)
        result = self._removal_cache.evaluate(self._selected, request)
        if request.top_k is not None:
            return self._record("context_effects", result)

        # Preserve the cumulative explicit selection in this view's dashboard.
        rows = pd.concat([self._removals, result.removals], ignore_index=True)
        self._removals = rows.drop_duplicates("context_position", ignore_index=True)
        self._results["context_effects"] = replace(
            result,
            removals=self._removals,
            n_rows_checked=len(self._removals),
            search_complete=len(self._removals) == result.n_context_rows,
            n_invalid_rows=int(self._removals.error.notna().sum()),
        )
        return replace(result, _info=self._plot_info)

    def _context_key(self, reference_positions, n_permutations, random_state, max_evaluations):
        _, reference, _, fits = contribution_plan(
            self._selected, reference_positions, n_permutations, random_state
        )
        key = (self._selected.position, self._class_label, reference, n_permutations, random_state)
        if key in self._cache.context_values:
            fits = 0
        if max_evaluations is not None and fits > _budget(max_evaluations):
            raise ValueError(f"Upper bound of {fits} subset fits exceeds max_evaluations.")
        return key, fits

    def context_contributions(
        self,
        *,
        reference_positions: Sequence[int],
        n_permutations: int | None = None,
        random_state: int = 0,
        max_evaluations: int | None = None,
    ) -> ContextContributions:
        """Attribute the change from a fixed reference subset using context Shapley.

        Keep at least one reference row (two classes for classification).
        Exact enumeration supports up to ten additional rows. Supply
        n_permutations to sample orders for larger contexts.
        """
        reference = tuple(reference_positions)
        key, _ = self._context_key(reference, n_permutations, random_state, max_evaluations)
        if key not in self._cache.context_values:
            self._cache.context_values[key] = context_contributions(
                self._selected.run,
                reference_positions=reference,
                n_permutations=n_permutations,
                random_state=random_state,
                **self._settings,
            )
        else:
            self._run.usage.cache_hits += 1
        return self._record("context_contributions", self._cache.context_values[key])

    def counterfactuals(
        self,
        *,
        target: float,
        allowed_values: Mapping[Hashable, Iterable] | None = None,
        features: Sequence[Hashable] | None = None,
        constraints: Mapping[Hashable, Mapping[str, object]] | None = None,
        direction: Literal["at_least", "at_most"] = "at_most",
        max_evaluations: int = 1024,
        top_k: int = 5,
        validate_edit: Callable[[pd.DataFrame], pd.Series] | None = None,
        diverse: bool = False,
    ) -> Counterfactuals:
        """Search editable features under a threshold, optional costs and feasibility rules."""
        selected = self._selected
        if sum(arg is not None for arg in (features, allowed_values, constraints)) != 1:
            raise ValueError("Supply exactly one of features, allowed_values or constraints.")
        if isinstance(features, Mapping):
            raise ValueError("Pass explicit grids as allowed_values.")
        costs = {}
        if features is not None:
            allowed_values = _response_grids(selected, None, features)
        if constraints is not None:
            allowed_values, costs = edit_domain(selected.query, constraints)
        result = _search(
            self._selected,
            target,
            direction,
            allowed_values,
            max_evaluations,
            top_k,
            cache=self._scores,
            costs=costs,
            validate_edit=validate_edit,
            diverse=diverse,
        )
        return self._record("counterfactuals", result)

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

    By default, show up to eight individually checked context rows. Supply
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
