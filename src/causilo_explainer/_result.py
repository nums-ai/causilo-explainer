"""Portable output shared by analysis results. Rendering is opt-in."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date, time
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .dashboard import PlotInfo, PredictionDashboard


def portable(value):
    """Preserve order, duplicate labels and multi-axis grids in strict JSON."""
    if isinstance(value, pd.DataFrame):
        return {
            "index": portable(value.index.tolist()),
            "columns": portable(value.columns.tolist()),
            "column_names": portable(value.columns.names),
            "data": [portable(row) for row in value.itertuples(index=False, name=None)],
        }
    if isinstance(value, pd.Series):
        return {"index": portable(value.index.tolist()), "data": portable(value.tolist())}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: portable(getattr(value, f.name)) for f in fields(value) if not f.name.startswith("_")
        }
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: portable(item) for key, item in value.items()}
        return [{"key": portable(key), "value": portable(item)} for key, item in value.items()]
    if isinstance(value, (list, tuple, range)):
        return [portable(item) for item in value]
    if value is pd.NA or value is pd.NaT or value is None:
        return None
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return None if np.isnat(value) else str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (date, time, pd.Timedelta)):
        return value.isoformat()
    return str(value)


class Exportable:
    def to_dict(self) -> dict:
        """Return a detached, JSON-compatible snapshot of the public fields."""
        return portable(self)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize without non-standard NaN or Infinity literals."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)


@dataclass(frozen=True, kw_only=True)
class AnalysisResult(Exportable):
    """Computed data with an optional notebook view, independent of the model."""

    _info: PlotInfo | None = field(default=None, repr=False, compare=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a detached table for this analysis."""
        raise NotImplementedError

    def plot(self) -> PredictionDashboard:
        """Build a dashboard for this result without calling the model."""
        from .dashboard import render

        if self._info is None:
            raise ValueError("Use Explainer(model).analyze(X) to create plottable results.")
        return render(self._info, [self])

    def _repr_html_(self) -> str:
        if self._info is None:
            return self.to_dataframe().to_html()
        return self.plot()._repr_html_()

    # Compatibility with the original dashboard-returning API.
    @property
    def result(self):
        return self

    def to_html(self, *, fragment: bool = False) -> str:
        return self.plot().to_html(fragment=fragment)

    def save_html(self, path: str | Path, *, fragment: bool = False) -> Path:
        return self.plot().save_html(path, fragment=fragment)
