"""Create an interactive view of one retained prediction."""

import json
from dataclasses import dataclass, field
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Generic, TypeVar
from uuid import uuid4

import numpy as np
import pandas as pd

from ._result import portable
from .context_sensitivity import ContextSensitivity
from .counterfactuals import Counterfactuals
from .feature_effects import FeatureEffects, FeatureResponse
from .global_effects import GlobalEffects
from .responses import PartialDependence, WhatIf

Result = TypeVar("Result")


@dataclass(frozen=True)
class PredictionDashboard(Generic[Result]):
    """Precomputed results that can be displayed in a notebook or saved as HTML."""

    _data: dict = field(repr=False)
    result: Result

    def to_html(self, *, fragment: bool = False) -> str:
        """Render the analysis as standalone HTML or embeddable markup."""
        template = files(__package__).joinpath("_dashboard.html").read_text(encoding="utf-8")
        hosts = {
            "contributions": self._data["baseline"] is not None,
            "curve": any(item["curve"] for item in self._data["features"]),
            "context-plot": bool(self._data["removals"]),
        }
        for host, visible in hosts.items():
            if not visible:
                tag = f'id="causilo-view-{host}"'
                template = template.replace(tag + " data-visualize-await-ready", tag)
        prefix = "causilo-analysis-" + uuid4().hex
        payload = json.dumps(self._data, allow_nan=False).replace("<", "\\u003c")
        markup = (
            template.replace("causilo-view-analysis", prefix)
            .replace("causilo-view-", prefix + "-")
            .replace("__ANALYSIS_DATA__", payload, 1)
        )
        if fragment:
            return markup
        return (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>Causilo Explainer</title>"
            "<style>body{margin:0;padding:clamp(10px,2vw,28px);background:#fafbfc}"
            "h1{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}"
            "@media(prefers-color-scheme:dark){body{background:#101115}}</style>"
            "</head><body><main><h1>Causilo Explainer</h1>" + markup + "</main></body></html>"
        )

    def save_html(self, path: str | Path, *, fragment: bool = False) -> Path:
        """Write the interactive analysis to a file."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_html(fragment=fragment), encoding="utf-8")
        return output

    def _repr_html_(self) -> str:
        panels = sum(
            (
                self._data["baseline"] is not None,
                bool(self._data["removals"]),
                any(item["curve"] for item in self._data["features"]),
                bool(self._data["search"]),
                bool(self._data["scenarios"]),
                bool(self._data["comparisons"]),
                bool(self._data.get("globalEffects")),
            )
        )
        height = (185, 540, 710, 930, 1030, 1250, 1450, 1730)[panels]
        return (
            '<iframe title="Interactive prediction analysis" sandbox="allow-scripts" '
            f'style="border:0;width:100%;height:{height}px" srcdoc="'
            + escape(self.to_html(), quote=True)
            + '"></iframe>'
        )


def _comparison(result, labels):
    """Keep grid order and position even when query index labels repeat."""
    if isinstance(result, WhatIf):
        title = "What-if"
        scores = result.predictions
        settings = [
            name + " · " + ", ".join(f"{labels.get(k, k)} = {v}" for k, v in edits.items())
            for name, edits in result.scenarios.items()
        ]
    else:
        scores = result.individual
        title = " × ".join(str(labels.get(k, k)) for k in scores.columns.names)
        settings = (
            [" × ".join(map(str, point)) for point in scores.columns]
            if isinstance(scores.columns, pd.MultiIndex)
            else list(map(str, scores.columns))
        )
    return dict(
        title=title,
        settings=settings,
        scores=scores.to_numpy().tolist(),
        average=scores.mean(axis=0).tolist(),
    )


@dataclass(frozen=True)
class PlotInfo:
    """Only display metadata. Never retain the estimator or training table."""

    current: dict
    labels: dict
    scores: tuple[float, ...]
    index: tuple
    class_label: object
    focused: bool


def _global_data(result: GlobalEffects, labels: dict) -> dict:
    """Embed only group statistics and display labels in the interactive view."""

    def label(name):
        return labels.get(name, str(name))

    def entries(table, paired=False):
        if table is None:
            return []
        return [
            {
                "name": f"{label(row.feature_a)} × {label(row.feature_b)}"
                if paired
                else label(row.feature),
                "magnitude": row.mean_abs_interaction if paired else row.mean_abs_contribution,
                "mean": row.mean_interaction if paired else row.mean_contribution,
                "low": row.p10,
                "high": row.p90,
                "positive": row.positive_fraction,
            }
            for row in table.itertuples(index=False)
        ]

    def section(name, features, pairs):
        return {
            "name": name,
            "count": int(features.n.iat[0]),
            "features": entries(features),
            "pairs": entries(pairs, True),
        }

    groups = [section("All sampled rows", result.summary, result.interactions)]
    if result.by_group is not None:
        width = len(result.summary)
        pairs = result.interactions_by_group
        n_pairs = 0 if result.interactions is None else len(result.interactions)
        for i, start in enumerate(range(0, len(result.by_group), width)):
            features = result.by_group.iloc[start : start + width]
            name = portable(features.group.iat[0])
            groups.append(
                section(
                    "Missing" if name is None else str(name),
                    features,
                    pairs.iloc[i * n_pairs : (i + 1) * n_pairs] if pairs is not None else None,
                )
            )
    return {"groups": groups, "total": result.n_queries, "reference": result.reference.label}


def render(info: PlotInfo, results, *, context_labels=None) -> PredictionDashboard[None]:
    labels = info.labels
    rows = list(info.scores)
    prediction = float(np.mean(rows))
    ids = {name: str(i) for i, name in enumerate(info.current)}
    curves = {}
    comparisons = []
    attribution = removals = search = scenarios = None
    coverage = None
    global_data = None
    for result in results:
        if isinstance(result, FeatureEffects):
            attribution = result
        elif isinstance(result, GlobalEffects):
            global_data = _global_data(result, labels)
        elif isinstance(result, FeatureResponse):
            curves[result.feature] = result.to_dataframe()
        elif isinstance(result, ContextSensitivity):
            removals = result.removals
            coverage = {
                "checked": result.n_rows_checked,
                "range": result.prediction_range,
                "largestChange": result.max_abs_change,
                "threshold": result.threshold,
                "crossings": result.threshold_crossings,
                "method": result.method,
                "total": result.n_context_rows,
                "ranked": result.method == "ranked",
                "invalid": result.n_invalid_rows,
                "groups": result.n_groups,
                "invalidGroups": result.n_invalid_groups,
            }
        elif isinstance(result, Counterfactuals):
            search = result
        elif isinstance(result, WhatIf) and info.focused:
            scenarios = result
        elif isinstance(result, (PartialDependence, WhatIf)):
            comparisons.append(_comparison(result, labels))

    search_data = None
    visible = set(curves)
    scenario_data = []
    if scenarios is not None:
        for j, (name, edits) in enumerate(scenarios.scenarios.items()):
            visible.update(edits)
            scenario_data.append(
                {
                    "name": name,
                    "prediction": float(scenarios.predictions.iat[0, j]),
                    "changes": [
                        {"feature": ids[k], "value": _display_value(v)} for k, v in edits.items()
                    ],
                }
            )
    if search is not None:
        trace = search._trace
        visible.update(name for c in trace for name in c.changes)

        def serialize(candidate):
            return {
                "changes": [
                    {"feature": ids[name], "value": _display_value(value)}
                    for name, value in candidate.changes.items()
                ],
                "prediction": candidate.prediction,
                "distance": float(candidate.distance),
                "cost": float(candidate.cost),
            }

        search_data = {
            "target": float(search.target),
            "direction": search.direction,
            "examined": int(search.n_evaluations),
            "rejected": int(search.n_rejected),
            "weighted": search.weighted,
            "diverse": search.diverse,
            "originalValid": search.original_valid,
            "complete": search.search_complete,
            "limit": int(search.top_k),
            "candidates": [serialize(c) for c in search.candidates],
            "evaluated": [serialize(c) for c in trace],
        }
    return PredictionDashboard(
        {
            "prediction": prediction,
            "globalEffects": global_data,
            "comparisons": comparisons or [],
            "originals": rows,
            "rowLabels": [str(label) for label in info.index] if comparisons else [],
            "baseline": None if attribution is None else attribution.baseline,
            "reference": None if attribution is None else portable(attribution.reference),
            "classLabel": None if info.class_label is None else str(info.class_label),
            "probability": info.class_label is not None,
            "features": [
                {
                    "name": ids[name],
                    "label": labels.get(name, str(name)),
                    "current": _display_value(info.current[name]),
                    "contribution": None
                    if attribution is None
                    else float(attribution.contributions.at[name]),
                    "curve": [
                        {
                            "value": _display_value(row.value),
                            "prediction": row.prediction,
                            "change": row.change,
                        }
                        for row in curves[name].itertuples(index=False)
                    ]
                    if name in curves
                    else [],
                }
                for name in ids
                if attribution is not None or name in visible
            ],
            "contextCoverage": coverage,
            "removals": []
            if removals is None
            else [
                {
                    "row": int(row.context_position),
                    "label": (context_labels or {}).get(row.context_position),
                    "prediction": None if row.error is not None else row.prediction,
                    "change": None if row.error is not None else row.change,
                    "error": row.error,
                }
                for row in removals.itertuples(index=False)
            ],
            "search": search_data,
            "scenarios": scenario_data,
        },
        None,
    )


def _display_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value if isinstance(value, (int, float, bool, str)) else str(value)
