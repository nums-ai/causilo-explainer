"""Structured results, isolated snapshots and opt-in rendering."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from causilo_explainer import (
    ContextContributions,
    ContextEffects,
    Counterfactuals,
    FeatureEffects,
    FeatureResponse,
    PartialDependence,
    PredictionDashboard,
    WhatIf,
)
from causilo_explainer.analysis import analyze

from ._fixtures import Fit
from .test_prediction_analysis import Classifier, Regressor


def session(classification=False):
    X = pd.DataFrame({"x": [0, 1, 5], "z": [2, 2, 2]}, index=[6, 6, 6])
    y = pd.Series(["stay", "churn", "stay"] if classification else [1, 2, 4], index=X.index)
    model = Fit(Classifier() if classification else Regressor()).fit(X, y)
    return analyze(model.run(X.iloc[:2]))


def test_results_are_data_before_rendering():
    row = session().row(1)
    with (
        patch("causilo_explainer.dashboard.render", side_effect=AssertionError),
        patch("causilo_explainer.analysis.render", side_effect=AssertionError),
    ):
        effects = row.feature_effects()
        curve = row.feature_response("x", [1, 2])
        removals = row.context_effects([0])
        context = row.context_contributions(reference_positions=[0])
        scenario = row.what_if({"x": np.int64(2)})
        search = row.counterfactuals(target=13, direction="at_least", allowed_values={"x": [2, 3]})
        assert isinstance(effects, FeatureEffects)
        assert effects.baseline + effects.contributions.sum() == pytest.approx(row.prediction)
        assert isinstance(curve, FeatureResponse)
        assert curve.values.tolist() == [1, 2]
        assert curve.predictions.tolist() == [11, 13]
        assert isinstance(removals, ContextEffects)
        assert removals.changes.loc[0] == -1
        assert isinstance(context, ContextContributions)
        assert isinstance(scenario, WhatIf)
        assert scenario.change == 2
        assert isinstance(search, Counterfactuals)
        assert search.distances[0] == search.candidates[0].distance
        results = [effects, curve, removals, context, scenario, search]
        for result in results:
            assert isinstance(result.to_dataframe(), pd.DataFrame)
            assert json.loads(result.to_json(indent=2)) == result.to_dict()
        payload = json.loads(row.to_json())
        assert payload["feature_responses"][0] == curve.to_dict()
        assert payload["what_if"]["change"] == 2
        assert payload["counterfactuals"]["target"] == 13
        assert "_trace" not in payload["counterfactuals"]
        assert "_info" not in payload["feature_effects"]
        assert payload["context_contributions"] == context.to_dict()

    with patch.object(type(row._run), "scores", side_effect=AssertionError):
        for result in results:
            assert isinstance(result.plot(), PredictionDashboard)
            assert "<iframe" in result._repr_html_()
        assert row.dashboard()._data["contextAttribution"] == context.to_dict()
        assert row.to_dict() == payload


def test_multiple_rows_and_grid_preserve_order():
    batch = session()
    response = batch.feature_response({"x": [1, 2], "z": [2, 4]})
    assert isinstance(response, PartialDependence)
    table = json.loads(response.to_json())["individual"]
    assert table["index"] == [6, 6]
    assert table["columns"] == [[1, 2], [1, 4], [2, 2], [2, 4]]
    assert table["column_names"] == ["x", "z"]
    assert table["data"] == response.individual.values.tolist()
    pd.testing.assert_frame_equal(response.to_dataframe(), response.individual)
    assert response.plot()._data["comparisons"][0]["average"] == response.average.tolist()
    edits = batch.what_if({"one": {"x": 1}, "two": {"x": 2}})
    assert edits.to_dataframe().scenario.tolist() == ["one", "two", "one", "two"]
    assert "feature_effects" not in batch.to_dict()
    assert batch.to_dict()["predictions"]["index"] == [6, 6]


def test_class_order_and_unavailable_removal():
    batch = session(True)
    assert batch.to_dict()["probabilities"]["columns"] == ["stay", "churn"]
    row = batch.row(np.int64(0), class_label="churn")
    result = row.context_effects([1])
    record = json.loads(result.to_json())["removals"]["data"][0]
    assert record[:3] == [1, None, None]
    assert "two classes" in record[3]
    assert json.loads(row.to_json())["query_position"] == 0
    assert "context_effects" not in batch.to_dict()


def test_exports_and_plots_do_not_mutate_cached_answers():
    row = session().row(1)
    result = row.what_if({"x": 3})
    payload = row.to_dict()
    payload["what_if"]["scenarios"]["edited"]["x"] = 42
    result.predictions.iloc[0, 0] = 42
    assert row.to_dict()["what_if"]["prediction"] == 15
    before = row.dashboard()
    row.what_if({"x": 1})
    assert before._data["scenarios"][0]["prediction"] == 15
    assert row.dashboard()._data["scenarios"][0]["prediction"] == 11
    empty = row.counterfactuals(target=100, direction="at_least", allowed_values={"x": [2]})
    assert empty.to_dataframe().columns.tolist() == ["changes", "prediction", "distance"]
    assert empty.to_dict()["candidates"] == []


def test_offline_dashboard_public_labels_and_distances():
    row = session().row(1)
    row.context_effects([0])
    row.feature_response("x", [1, 2])
    row.counterfactuals(target=13, direction="at_least", allowed_values={"x": [2, 3]})
    view = row.dashboard(context_labels={0: "</script>public", 1: "unrequested"})
    assert view._data["removals"][0]["label"] == "</script>public"
    assert row.dashboard()._data["removals"][0]["label"] is None
    assert view._data["search"]["evaluated"][0]["distance"] > 0
    html = view.to_html()
    assert "unrequested" not in html and "</script>public" not in html
    assert "await import(" not in html
    assert 'type="range"' in html
    assert "<main><h1>Causilo Explainer</h1>" in html
    assert "<main>" not in view.to_html(fragment=True)
