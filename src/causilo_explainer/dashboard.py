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

from .context_effects import ContextContributions, ContextEffects
from .counterfactuals import Counterfactuals
from .feature_effects import FeatureEffects, FeatureResponse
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
            "<style>:root{color-scheme:light dark;--foreground:CanvasText;--border:GrayText;"
            "--muted-foreground:GrayText;--viz-series-1:light-dark(#276478,#7ec9df);"
            "--viz-series-2:light-dark(#417854,#9ccc9c)}"
            "input,select,button{box-sizing:border-box;max-width:100%;font:inherit;color:inherit;"
            "background:Canvas;border:1px solid var(--border);border-radius:7px;padding:.32rem .55rem}"
            "button{background:ButtonFace;color:ButtonText} h2{font-size:1.25rem} h3{font-size:1rem}"
            ".text-small{font-size:.85rem} .tabular-nums{font-variant-numeric:tabular-nums}"
            "body{font:14px/1.5 system-ui;max-width:1024px;margin:1rem auto;padding:0 1rem}</style>"
            "</head><body>" + markup + "</body></html>"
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
                bool(self._data["contextAttribution"]),
                any(item["curve"] for item in self._data["features"]),
                bool(self._data["search"]),
                bool(self._data["scenarios"]),
                bool(self._data["comparisons"]),
            )
        )
        height = (90, 440, 550, 850, 850, 1150, 1250, 1600)[panels]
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


def render(info: PlotInfo, results) -> PredictionDashboard:
    labels = info.labels
    rows = list(info.scores)
    prediction = float(np.mean(rows))
    ids = {name: str(i) for i, name in enumerate(info.current)}
    curves = {}
    comparisons = []
    attribution = removals = search = scenarios = context = None
    for result in results:
        if isinstance(result, FeatureEffects):
            attribution = result
        elif isinstance(result, FeatureResponse):
            curves[result.feature] = result.to_dataframe()
        elif isinstance(result, ContextEffects):
            removals = result.removals
        elif isinstance(result, ContextContributions):
            context = result.to_dict()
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
            }

        search_data = {
            "target": float(search.target),
            "direction": search.direction,
            "examined": int(search.n_evaluations),
            "complete": search.search_complete,
            "limit": int(search.top_k),
            "candidates": [serialize(c) for c in search.candidates],
            "evaluated": [serialize(c) for c in trace],
        }
    return PredictionDashboard(
        {
            "prediction": prediction,
            "comparisons": comparisons or [],
            "originals": rows,
            "rowLabels": [str(label) for label in info.index] if comparisons else [],
            "baseline": None if attribution is None else attribution.baseline,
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
            "contextAttribution": context,
            "removals": []
            if removals is None
            else [
                {
                    "row": int(row.context_position),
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
