"""Exercise the same questions on one prediction and a whole run."""

import pandas as pd
import pytest

from tfm_toolkit import Predictor
from tfm_toolkit.interpretability import analyze, partial_dependence, what_if

from .test_edit_rules import Classifier
from .test_shared_replay import retained


class Model:
    task = "regression"

    def prepare(self, x, y):
        return lambda q: q.x * q.z


def sample():
    return retained(Model(), pd.DataFrame({"x": [1, 3], "z": [2, 4]}, index=["A", "A"]))


def test_compare_then_focus():
    run = sample()
    session = analyze(run)
    curve = session.feature_response("x").result
    pd.testing.assert_frame_equal(curve.individual, partial_dependence(run, {"x": [1, 3]}).individual)
    assert curve.average.tolist() == [3, 9]
    edits = {"x": 2, "z": 4}
    result = session.what_if(edits).result
    pd.testing.assert_frame_equal(result.changes, what_if(run, {"edited": edits}).changes)
    assert len(session.dashboard()._data["comparisons"]) == 2
    for method in (
        session.feature_effects,
        session.context_effects,
        lambda: session.counterfactuals(target=3, features=["x"]),
    ):
        with pytest.raises(ValueError, match="row"):
            method()
    one = session.row(1)
    assert one.prediction == 12
    assert one.feature_response("x", [1, 3]).result.prediction.tolist() == [4, 12]
    assert one.what_if(edits).result.changes.iat[0, 0] == -4
    assert one.counterfactuals(target=4, features=["x"]).result.candidates[0].changes == {"x": 1}


def test_joint_grids_and_snapshots():
    session = analyze(sample())
    grid = {"x": [1, 3], "z": [2, 4]}
    view = session.feature_response(grid)
    assert view.result.average.tolist() == [2, 4, 6, 12]
    view.result.individual.iloc[0, 0] = -1
    assert session.dashboard()._data["comparisons"][0]["scores"][0][0] == 2
    one = session.row(0)
    assert one.feature_response(grid).result.individual.shape == (1, 4)
    assert one.feature_response({"x": [1, 3]}).result.prediction.tolist() == [2, 6]
    one.what_if({"<deal>": {"x": 2}, "other": {"z": 5}})
    assert "<deal>" not in one.dashboard().to_html()
    assert "comparison" in one.dashboard()._repr_html_()
    with pytest.raises(ValueError, match="max_evaluations"):
        session.feature_response(grid, max_evaluations=7)
    with pytest.raises(ValueError, match="max_evaluations"):
        one.feature_response(grid, max_evaluations=3)
    with pytest.raises(ValueError, match="max_evaluations"):
        one.feature_response("x", range(10), max_evaluations=3)


def test_class_and_ambiguous_requests():
    table = pd.DataFrame({"price": [4, 8]})
    run = (
        Predictor(backend=Classifier())
        .fit(table, pd.Series(["a", "b"]))
        .predict_with_context(table, retain_for_explanation=True)
    )
    with pytest.raises(ValueError, match="class_label"):
        analyze(run)
    session = analyze(run, class_label="a")
    assert session.feature_response("price", [5]).result.average.iloc[0] == 0.25
    assert session.row(0).what_if({"price": 5}).result.class_label == "a"
    with pytest.raises(ValueError, match="mix"):
        session.what_if({"price": 2, "offer": {"price": 4}})
    with pytest.raises(ValueError, match="values"):
        session.feature_response({"price": [1]}, [2])
    with pytest.raises(ValueError, match="allowed_values"):
        session.row(0).counterfactuals(target=0.5, features=["price"], allowed_values={"price": [5]})
    with pytest.raises(ValueError, match="query_position"):
        session.row(2)


def test_rejected_scenarios_preserve_previous_comparison():
    model = Classifier()
    table = pd.DataFrame({"price": [4, 8]})
    run = (
        Predictor(backend=model)
        .fit(table, pd.Series(["a", "b"]))
        .predict_with_context(table, retain_for_explanation=True)
    )
    model.calls.clear()
    session = analyze(run, class_label="b")
    assert not model.calls
    session.what_if({"price": 5})
    with pytest.raises(ValueError, match="rejected"):
        session.what_if(
            {"offer": {"price": 10}, "invalid": {"price": 12}},
            validate_edit=lambda rows: rows.price.le(10),
        )
    snapshot = session.dashboard()
    assert snapshot._data["comparisons"][0]["average"] == [0.75]
    assert snapshot._data["classLabel"] == "b"
    assert len(model.calls) == 1
