"""Create an interactive view of a single analysis result."""

import json
from dataclasses import dataclass, field
from html import escape
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from ._result import AnalysisResult, portable
from .context_sensitivity import ContextSensitivity
from .counterfactuals import Counterfactuals
from .feature_effects import FeatureEffects, FeatureResponse
from .global_effects import GlobalEffects
from .responses import PartialDependence, WhatIf


@dataclass(frozen=True)
class ResultPlot:
    """Precomputed results that can be displayed in a notebook or saved as HTML."""

    _data: dict = field(repr=False)
    result: AnalysisResult
    _kind: str

    def to_html(self, *, fragment: bool = False) -> str:
        """Render the analysis as standalone HTML or embeddable markup."""
        root = files(__package__)
        plots = root.joinpath("_plots")
        template = (
            root.joinpath("_plot.html")
            .read_text(encoding="utf-8")
            .replace("__PLOT_MARKUP__", plots.joinpath(self._kind + ".html").read_text(encoding="utf-8"))
            .replace("__PLOT_SCRIPT__", plots.joinpath(self._kind + ".js").read_text(encoding="utf-8"))
        )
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
        return (
            '<iframe title="Interactive prediction analysis" sandbox="allow-scripts" '
            'style="border:0;width:100%;height:560px" srcdoc="'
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


def render(info: PlotInfo, result: AnalysisResult) -> ResultPlot:
    """Serialize just the data used by one plot."""
    labels = info.labels
    data: dict = dict(
        prediction=float(np.mean(info.scores)),
        count=len(info.scores),
        classLabel=None if info.class_label is None else str(info.class_label),
        probability=info.class_label is not None,
    )

    ids = {key: i for i, key in enumerate(info.current)}

    def changes(edits):
        return [
            {"feature": ids[k], "label": labels.get(k, str(k)), "value": _display_value(v)}
            for k, v in edits.items()
        ]

    if isinstance(result, FeatureEffects):
        kind = "effects"
        data.update(
            baseline=result.baseline,
            reference=portable(result.reference),
            features=[
                dict(
                    label=labels.get(k, str(k)),
                    current=_display_value(v),
                    contribution=float(result.contributions.at[k]),
                )
                for k, v in info.current.items()
            ],
        )
    elif isinstance(result, FeatureResponse):
        kind = "curve"
        name = result.feature
        data["features"] = [
            dict(
                label=labels.get(name, str(name)),
                current=_display_value(info.current[name]),
                curve=[
                    dict(value=_display_value(row.value), prediction=row.prediction, change=row.change)
                    for row in result.to_dataframe().itertuples(index=False)
                ],
            )
        ]
    elif isinstance(result, GlobalEffects):
        kind = "global"
        data["globalEffects"] = _global_data(result, labels)
    elif isinstance(result, ContextSensitivity):
        kind = "context"
        data["removals"] = [
            dict(
                row=int(row.context_position),
                prediction=None if row.error is not None else row.prediction,
                change=None if row.error is not None else row.change,
                error=row.error,
            )
            for row in result.removals.itertuples(index=False)
        ]
        data["contextCoverage"] = {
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
    elif isinstance(result, WhatIf) and info.focused:
        kind = "scenarios"
        data["scenarios"] = [
            dict(name=name, prediction=float(result.predictions.iat[0, j]), changes=changes(edits))
            for j, (name, edits) in enumerate(result.scenarios.items())
        ]
    elif isinstance(result, (PartialDependence, WhatIf)):
        kind = "comparison"
        data["originals"] = list(info.scores)
        data.update(comparison=_comparison(result, labels), rowLabels=list(map(str, info.index)))
    elif isinstance(result, Counterfactuals):
        kind = "search"
        data["search"] = {
            "target": float(result.target),
            "direction": result.direction,
            "examined": int(result.n_evaluations),
            "rejected": int(result.n_rejected),
            "weighted": result.weighted,
            "diverse": result.diverse,
            "originalValid": result.original_valid,
            "complete": result.search_complete,
            "limit": int(result.top_k),
            "evaluated": [
                dict(
                    changes=changes(c.changes),
                    prediction=c.prediction,
                    distance=float(c.distance),
                    cost=float(c.cost),
                )
                for c in result._trace
            ],
        }
    else:
        raise TypeError(f"Unsupported plot result: {type(result).__name__}")
    return ResultPlot(data, result, kind)


def _display_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value if isinstance(value, (int, float, bool, str)) else str(value)
