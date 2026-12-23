"""Aggregate local feature attributions using one score and one reference."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from math import ceil
from numbers import Integral
from typing import TypeAlias

import numpy as np
import pandas as pd

from ._prediction import PredictionTarget
from ._result import AnalysisResult
from .feature_effects import FeatureReference
from .shapley import FeatureShapley
from .shapley.feature import check_replay
from .shapley.maskers import score_masks

Pair: TypeAlias = tuple[Hashable, Hashable]


@dataclass(frozen=True)
class GlobalEffects(AnalysisResult):
    """Feature contributions across sampled queries, with optional group summaries."""

    summary: pd.DataFrame
    individual: pd.DataFrame
    positions: tuple[int, ...]
    n_queries: int
    class_label: object
    reference: FeatureReference
    quality: str | None
    random_state: int
    groups: pd.Series | None
    by_group: pd.DataFrame | None
    interactions: pd.DataFrame | None
    interactions_by_group: pd.DataFrame | None
    _observed: pd.DataFrame = field(repr=False, compare=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Return one row per feature, split by group when requested."""
        return (self.summary if self.by_group is None else self.by_group).copy()

    def distribution(self, feature: Hashable) -> pd.DataFrame:
        """Join local signed contributions to the observed values on demand."""
        if feature not in self.individual.columns:
            raise ValueError(f"Unknown feature {feature!r}.")
        table = pd.DataFrame(
            {
                "query_position": self.positions,
                "value": self._observed[feature].array,
                "contribution": self.individual[feature].array,
            },
            index=self.individual.index,
        )
        if self.groups is not None:
            table["group"] = self.groups.array
        return table.copy()


def sample_positions(n, focused, max_samples, random_state) -> tuple[int, ...]:
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer.")
    if max_samples is not None and (
        isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples <= 0
    ):
        raise ValueError("max_samples must be a positive integer or None.")
    if focused is not None:
        return (focused.position,)
    if max_samples is None or max_samples >= n:
        return tuple(range(n))
    rng = np.random.default_rng(random_state)
    return tuple(sorted(int(i) for i in rng.choice(n, size=max_samples, replace=False)))


def group_labels(queries, groupby, positions):
    if groupby is None:
        return None
    if isinstance(groupby, pd.Series):
        if not groupby.index.equals(queries.index):
            raise ValueError("groupby must be a Series aligned to the original query index.")
        labels = groupby
    elif isinstance(groupby, Hashable) and groupby in queries.columns:
        labels = queries[groupby]
    else:
        raise ValueError("Use a query column or an aligned Series for groupby.")
    selected = labels.iloc[list(positions)].copy()
    if any(not isinstance(v, Hashable) for v in selected):
        raise ValueError("Group labels must be hashable.")
    return selected


def pair_masks(
    columns: pd.Index, interactions: Sequence[Pair] | None
) -> dict[Pair, tuple[int, int, int]]:
    if interactions is None:
        return {}
    if isinstance(interactions, (str, bytes)) or not isinstance(interactions, Sequence):
        raise ValueError("Supply a sequence of feature pairs for interactions.")
    bits = {name: 1 << i for i, name in enumerate(columns)}
    full = (1 << len(columns)) - 1
    pairs = {}
    for pair in interactions:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Supply two features per interaction pair.")
        left, right = pair
        if left not in bits or right not in bits or left == right:
            raise ValueError("Each interaction requires two different query features.")
        if (left, right) in pairs or (right, left) in pairs:
            raise ValueError("Supply each interaction pair once.")
        pairs[left, right] = full ^ bits[left], full ^ bits[right], full ^ (bits[left] | bits[right])
    return pairs


@dataclass
class InteractionCache:
    """Share masked values across overlapping pairs on one retained score."""

    scores: dict[tuple, dict[int, float]] = field(default_factory=dict)

    def _missing(self, key, pairs):
        return {mask for masks in pairs.values() for mask in masks} - self.scores.get(key, {}).keys()

    def cost(self, key, pairs, settings: FeatureShapley, batch: int) -> tuple[int, int]:
        missing = self._missing(key, pairs)
        if not missing:
            return 0, 0
        donors = len(settings.background) if settings.background is not None else 1
        rows = len(missing) * donors + 1
        return rows + batch, ceil(rows / settings.batch_size) + 1

    def evaluate(self, target: PredictionTarget, pairs, settings: FeatureShapley) -> list[float]:
        key = target.position, target.class_label
        missing = self._missing(key, pairs)
        known = self.scores.setdefault(key, {})
        if missing:
            query = target.query
            background = settings.background
            if background is not None:
                background = background.reindex(columns=query.columns)
            full = (1 << query.shape[1]) - 1
            scores, _ = score_masks(
                query,
                lambda rows: target.scores(rows)[:, None],
                [*sorted(missing), full],
                background,
                settings.batch_size,
                1,
            )
            check_replay(
                target.run,
                scores[full][0],
                np.asarray(target.prediction),
                target.scores,
                target.run.queries,
                target.position,
            )
            known.update({m: float(scores[m][0]) for m in missing})
        else:
            target.run.usage.cache_hits += 1
        return [
            target.prediction - known[left] - known[right] + known[both]
            for left, right, both in pairs.values()
        ]


def _summary(values: np.ndarray, names, *, paired=False) -> pd.DataFrame:
    """Rank by magnitude and keep direction and spread in the same table."""
    labels = (
        {"feature_a": [x for x, _ in names], "feature_b": [y for _, y in names]}
        if paired
        else {"feature": list(names)}
    )
    measure = "interaction" if paired else "contribution"
    quantiles = np.quantile(values, [0.1, 0.9], axis=0)
    return pd.DataFrame(
        {
            **labels,
            "n": len(values),
            f"mean_abs_{measure}": np.abs(values).mean(axis=0),
            f"mean_{measure}": values.mean(axis=0),
            "p10": quantiles[0],
            "p90": quantiles[1],
            "positive_fraction": (values > 0).mean(axis=0),
        }
    ).sort_values(f"mean_abs_{measure}", ascending=False, kind="stable", ignore_index=True)


def _summaries(values, names, groups, *, paired=False):
    overall = _summary(values, names, paired=paired)
    if groups is None:
        return overall, None
    # Factorize by position so duplicate index labels and missing groups survive.
    codes, labels = pd.factorize(groups, sort=False, use_na_sentinel=False)
    tables = []
    for code, label in enumerate(labels):
        table = _summary(values[codes == code], names, paired=paired)
        table.insert(0, "group", [label] * len(table))
        tables.append(table)
    return overall, pd.concat(tables, ignore_index=True)


def aggregate(
    *,
    queries,
    positions,
    n_queries,
    class_label,
    reference,
    quality,
    random_state,
    groups,
    contributions,
    pairs,
    contrasts,
) -> GlobalEffects:
    observed = queries.iloc[list(positions)].copy()
    individual = pd.DataFrame(contributions, columns=queries.columns, index=observed.index)
    summary, by_group = _summaries(individual.to_numpy(), queries.columns, groups)
    interactions = interactions_by_group = None
    if pairs:
        interactions, interactions_by_group = _summaries(
            np.asarray(contrasts), pairs, groups, paired=True
        )
    return GlobalEffects(
        summary=summary,
        individual=individual,
        positions=positions,
        n_queries=n_queries,
        class_label=class_label,
        reference=reference,
        quality=quality,
        random_state=int(random_state),
        groups=groups,
        by_group=by_group,
        interactions=interactions,
        interactions_by_group=interactions_by_group,
        _observed=observed,
    )
