"""Attribute one prediction and evaluate changes to its input values."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ._prediction import PredictionRun, PredictionTarget
from ._replay import score_edits
from ._result import AnalysisResult
from .shapley import FeatureShapley
from .shapley.adaptive import Quality, paired, plan


@dataclass(frozen=True)
class FeatureReference:
    """The population used to hide inputs. No reference values are exported."""

    kind: str
    label: str
    size: int
    population_size: int
    sampling_seed: int | None = None


@dataclass(frozen=True)
class FeatureEffects(AnalysisResult):
    prediction: float
    baseline: float
    contributions: pd.Series
    standard_errors: pd.Series | None
    class_label: object
    reference: FeatureReference | None = None
    estimator: str | None = None
    n_evaluations: int = 0
    n_permutations: int | None = None
    random_state: int | None = None
    quality: Quality | None = None
    stopped_early: bool = False

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "feature": self.contributions.index,
                "contribution": self.contributions.to_numpy(),
                "standard_error": None
                if self.standard_errors is None
                else self.standard_errors.to_numpy(),
            }
        )


@dataclass(frozen=True)
class FeatureResponse(AnalysisResult):
    """One feature swept for one prediction."""

    feature: Hashable
    prediction: float
    class_label: object
    values: pd.Series
    predictions: pd.Series
    changes: pd.Series

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"value": self.values, "prediction": self.predictions, "change": self.changes}
        )

    @property
    def result(self) -> pd.DataFrame:
        return self.to_dataframe()


@dataclass(frozen=True)
class _EffectsWithCurves:
    attribution: FeatureEffects
    response_curves: dict[Hashable, pd.DataFrame]


def attribution_settings(
    run: PredictionRun, explainer: FeatureShapley | None
) -> tuple[FeatureShapley, FeatureReference]:
    """Choose one reference for all rows and groups in a session."""
    name = run.reference_name
    if explainer is None:
        if isinstance(run.reference, pd.DataFrame):
            explainer = FeatureShapley(masker="background", background=run.reference, random_state=0)
        elif run.reference is None and run.context is not None:
            rows = run.context[0]
            donors = rows.sample(n=min(len(rows), 16), random_state=0)
            return FeatureShapley(
                masker="background", background=donors, random_state=0
            ), FeatureReference("training", name or "Training rows", len(donors), len(rows), 0)
        else:
            explainer = FeatureShapley(masker="missing", random_state=0)
    if explainer.background is None:
        return explainer, FeatureReference("missing", name or "All inputs missing", 0, 0)
    count = len(explainer.background)
    if count == 1:
        return explainer, FeatureReference("example", name or "Reference example", 1, 1)
    return explainer, FeatureReference("cohort", name or "Reference cohort", count, count)


def feature_contributions(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
    quality: Quality | None = None,
    settings: tuple[FeatureShapley, FeatureReference] | None = None,
    mask_scores: dict[int, float] | None = None,
) -> FeatureEffects:
    """Attribute a single prediction to its query features."""
    target = PredictionTarget.select(run, query_position, class_label)
    explainer, reference = settings or attribution_settings(run, explainer)
    work = plan(run.queries.shape[1], explainer, quality, run.probabilities is not None)
    if work.estimator == "paired":
        estimate = paired(target, explainer, work)
        names = run.queries.columns
        return FeatureEffects(
            target.prediction,
            estimate.baseline,
            pd.Series(estimate.values, index=names),
            pd.Series(estimate.errors, index=names),
            target.class_label,
            reference=reference,
            estimator="paired",
            n_evaluations=estimate.evaluations,
            n_permutations=estimate.paths,
            random_state=explainer.random_state,
            quality=quality,
            stopped_early=estimate.stopped_early,
        )
    if quality is not None:
        explainer = FeatureShapley(
            masker=explainer.masker,
            background=explainer.background,
            estimator="exact",
            batch_size=explainer.batch_size,
        )
    probabilities = run.probabilities
    if probabilities is not None:
        column = probabilities.columns.get_loc(target.class_label)
        probabilities = probabilities.iloc[[target.position], [column]]

        def score(rows):
            return run.predict(rows).iloc[:, [column]]
    else:
        score = run.predict

    one_query = replace(
        run,
        queries=target.query,
        predictions=run.predictions.iloc[[target.position]],
        predict=score,
        probabilities=probabilities,
    )
    result = explainer.explain(
        one_query, original_batch=(run.queries, target.position), _mask_scores=mask_scores
    )
    contributions = result.values.iloc[0]
    errors = None if result.standard_errors is None else result.standard_errors.iloc[0]
    if probabilities is None:
        baseline = result.base_values.iloc[0]
    else:
        baseline = result.base_values.iloc[0, 0]
        contributions = contributions.droplevel("class")
        if errors is not None:
            errors = errors.droplevel("class")
    return FeatureEffects(
        target.prediction,
        float(baseline),
        contributions,
        errors,
        target.class_label,
        reference=reference,
        estimator=result.estimator,
        n_evaluations=result.n_evaluations,
        n_permutations=result.n_permutations,
        random_state=result.random_state,
        quality=quality,
    )


def feature_response(
    run: PredictionRun,
    feature: Hashable,
    values: Iterable,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
) -> pd.DataFrame:
    """Score a series of values for one feature at fixed context."""
    target = PredictionTarget.select(run, query_position, class_label)
    return _response(target, feature, values)


def _response(target, feature, values, *, cache=None):
    query = target.query
    if feature not in query.columns:
        raise ValueError(f"Unknown feature {feature!r}.")
    values = list(values)
    if not values:
        raise ValueError("Supply at least one value to evaluate.")
    scores = score_edits(target, [{feature: value} for value in values], cache)
    return pd.DataFrame({"value": values, "prediction": scores, "change": scores - target.prediction})


def feature_effects(
    run: PredictionRun,
    *,
    features: Mapping[Hashable, Iterable] | Sequence[Hashable] | None = None,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
) -> _EffectsWithCurves:
    """Combine attribution with response curves for the same query and output."""
    target = PredictionTarget.select(run, query_position, class_label)
    attribution = feature_contributions(
        run,
        query_position=target.position,
        class_label=target.class_label,
        explainer=explainer,
    )
    grids = _response_grids(target, attribution, features)
    return _EffectsWithCurves(
        attribution, {feature: _response(target, feature, values) for feature, values in grids.items()}
    )


def _response_grids(target, attribution, features):
    grids = {}
    if isinstance(features, Mapping):
        grids = features
    else:
        context = target.run.context
        if context is None and features is not None:
            raise ValueError(
                "Supply explicit values or allowed_values, "
                "or use Explainer(model, context=(X_train, y_train))."
            )
        if context is not None:
            rows = context[0]
            if features is None:
                ranked = attribution.contributions.abs().sort_values(ascending=False, kind="stable")
                for feature in ranked.index:
                    column = rows[feature]
                    if (
                        pd.api.types.is_numeric_dtype(column)
                        and not pd.api.types.is_complex_dtype(column)
                        and not pd.api.types.is_bool_dtype(column)
                    ):
                        values = _default_grid(column, target.query[feature].iloc[0])
                        if values:
                            grids[feature] = values
                            break
            else:
                if isinstance(features, (str, bytes)):
                    features = [features]
                for feature in features:
                    if feature not in rows.columns:
                        raise ValueError(f"Unknown feature {feature!r}.")
                    values = _default_grid(rows[feature], target.query[feature].iloc[0])
                    if not values:
                        raise ValueError(f"Supply explicit values for feature {feature!r}.")
                    grids[feature] = values
    return grids


def _default_grid(column: pd.Series, current) -> list:
    observed = column.dropna().unique()
    if pd.api.types.is_complex_dtype(column):
        return []
    if pd.api.types.is_numeric_dtype(column):
        observed = np.sort(observed[np.isfinite(observed)])
        if not len(observed):
            return []
        points = np.linspace(0, len(observed) - 1, min(9, len(observed))).astype(int)
        numeric_values = set(observed[points])
        if not pd.isna(current) and np.isfinite(current):
            numeric_values.add(current)
        return sorted(numeric_values)
    values = list(observed[:9])
    if not pd.isna(current) and current not in values:
        values.append(current)
    return values
