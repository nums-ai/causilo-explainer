"""Public Causilo estimator contracts. No weights or network required."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causilo_explainer import Explainer, FeatureShapley


class Regressor:
    def __init__(self, scale=1, max_context=None):
        self.scale = scale
        self.max_context = max_context
        self.fits = 0

    def get_params(self, *, deep):
        return {"scale": self.scale, "max_context": self.max_context}

    def fit(self, X, y):
        self.fits += 1
        self.offset = np.mean(y)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns)
        return self

    def predict(self, X):
        return self.offset + self.scale * X.iloc[:, 0].fillna(0).to_numpy()


class Classifier(Regressor):
    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns)
        # The fitted class order differs from the target's first occurrence.
        self.classes_ = np.unique(y)
        self.calls = 0
        return self

    def predict(self, X):
        raise AssertionError("Calling predict would run Causilo twice.")

    def predict_proba(self, X):
        self.calls += 1
        p = X.x.fillna(0).to_numpy() / 10
        return np.column_stack([p, 1 - p])


@pytest.fixture(autouse=True)
def sdk(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "causilo",
        SimpleNamespace(
            CausiloClassifier=Classifier,
            CausiloRegressor=Regressor,
        ),
    )


@pytest.fixture
def table():
    return pd.DataFrame({"x": [1, 3, 8], "z": [4, 4, 4]}, index=[9, 9, 2])


def test_training_copy_isolated_from_edits_and_subset_refits(table):
    labels = pd.Series([1.0, 2.0, 3.0], index=table.index)
    model = Regressor(scale=2)
    explainer = Explainer(model, table, labels)
    query = table.iloc[[0]][["z", "x"]]
    analysis = explainer.explain(query)
    model.fit(table, labels + 100)
    table["x"] = 0
    labels[:] = 100
    query["x"] = 100
    assert analysis.prediction == 4
    assert analysis.feature_response("x").result.value.tolist() == [1, 3, 8]
    removal = analysis.context_sensitivity([0]).result.removals
    assert removal.prediction.tolist() == [4.5]
    assert analysis.what_if({"x": 2}).result.predictions.iat[0, 0] == 6
    assert model.fits == 1
    assert model.offset == 102
    assert explainer.explain(query).prediction == 202
    scores = analysis.scores
    scores.iloc[0] = 99
    assert analysis.prediction == 4


def test_fitted_estimator_never_refits_and_needs_explicit_grids(table):
    model = Regressor().fit(table, [0, 1, 2])
    analysis = Explainer(model).explain(table)
    pd.testing.assert_series_equal(analysis.scores, (table.x + 1.0).rename("prediction"))
    one = analysis.row(1)
    assert one.prediction == 4
    assert one.feature_effects().result.contributions["x"] == pytest.approx(3)
    assert one.feature_response("x", [1, 2]).result.prediction.tolist() == [2, 3]
    assert one.counterfactuals(target=2, allowed_values={"x": [1]}).result.candidates[0].prediction == 2
    for operation in (
        one.context_sensitivity,
        lambda: one.feature_response("x"),
        lambda: one.counterfactuals(target=2, features=["x"]),
    ):
        with pytest.raises(ValueError, match="X_train"):
            operation()
    assert model.fits == 1


def test_classifier_uses_fitted_order_and_one_probability_call(table):
    model = Classifier().fit(table, ["stay", "churn", "stay"])
    explainer = Explainer(model)
    with pytest.raises(ValueError, match="class_label"):
        explainer.explain(table).scores
    with pytest.raises(ValueError, match="Unknown class"):
        explainer.explain(table, class_label="absent")
    assert model.calls == 1
    both = explainer.explain(table, class_label="churn")
    np.testing.assert_allclose(both.scores, [0.1, 0.3, 0.8])
    assert both.row(0).class_label == "churn"
    assert both.row(0).prediction == pytest.approx(0.1)
    assert model.calls == 2
    single = explainer.explain(table.iloc[[0]])
    assert single.class_label == "stay"
    assert single.prediction == pytest.approx(0.9)
    assert model.calls == 3
    model.classes_ = model.classes_[::-1]
    with pytest.raises(ValueError, match="classes changed"):
        single.what_if({"x": 9})


def test_classification_dashboard_and_refit_errors(table, tmp_path):
    analysis = Explainer(Classifier(), table, np.array(["stay", "churn", "stay"])).explain(
        table,
        query_position=0,
        class_label="churn",
        shapley=FeatureShapley(masker="missing", estimator="exact"),
        feature_labels={"x": "<visits>"},
    )
    assert analysis.feature_effects().result.contributions["x"] == pytest.approx(0.1)
    assert "fewer than two classes" in analysis.context_sensitivity([1]).result.removals.error.iat[0]
    analysis.feature_response("x")
    analysis.what_if({"higher": {"x": 7}, "lower": {"x": 0}})
    analysis.counterfactuals(target=0.5, direction="at_least", features=["x"])
    view = analysis.dashboard()
    html = view.save_html(tmp_path / "view.html").read_text()
    assert "Causilo Explainer" in html and "<visits>" not in html
    assert "__ANALYSIS_DATA__" not in html


def test_validation_before_fitting_or_scoring(table):
    with pytest.raises(TypeError, match="CausiloClassifier"):
        Explainer(object())
    with pytest.raises(ValueError, match="fitted"):
        Explainer(Regressor())
    with pytest.raises(ValueError, match="both"):
        Explainer(Regressor(), table)
    with pytest.raises(ValueError, match="index"):
        Explainer(Regressor(), table, pd.Series([1, 2, 3]))
    with pytest.raises(ValueError, match="max_context"):
        Explainer(Regressor(max_context=2), table, [1, 2, 3])
    with pytest.raises(ValueError, match="two classes"):
        Explainer(Classifier(), table, [1, 1, 1])
    with pytest.raises(ValueError, match="missing"):
        Explainer(Regressor(), table, [1, np.nan, 2])
    with pytest.raises(ValueError, match="per training row"):
        Explainer(Regressor(), table, [0])
    explainer = Explainer(Regressor(), table, [0, 1, 2])
    with pytest.raises(ValueError, match="columns"):
        explainer.explain(table[["x"]])
    with pytest.raises(ValueError, match="nonempty"):
        explainer.explain(table.iloc[:0])
    with pytest.raises(ValueError, match="class_label"):
        explainer.explain(table, class_label=1)


def test_one_scenario_has_scalar_scores_and_many_require_tables(table):
    explainer = Explainer(Regressor(), table, [1, 2, 3])
    one = explainer.explain(table.iloc[[0]])
    scenario = one.what_if({"x": 3})
    assert scenario.result.prediction == 5
    assert scenario.result.change == 2
    assert "_data=" not in repr(scenario)
    for result in (
        one.what_if({"first": {"x": 1}, "second": {"x": 3}}).result,
        explainer.explain(table).what_if({"x": 3}).result,
    ):
        with pytest.raises(ValueError, match="predictions"):
            _ = result.prediction
        with pytest.raises(ValueError, match="changes"):
            _ = result.change


def test_prediction_session(table):
    model = Classifier().fit(table, ["stay", "churn", "stay"])
    analysis = Explainer(model).analyze(table)
    assert analysis.predictions.tolist() == ["stay", "stay", "churn"]
    assert analysis.probabilities.columns.tolist() == ["churn", "stay"]
    probabilities, predictions = analysis.probabilities, analysis.predictions
    probabilities.iloc[0, 0] = 1
    predictions.iloc[0] = "churn"
    assert analysis.row(0).class_label == "stay"
    assert analysis.row(0, class_label="churn").prediction == pytest.approx(0.1)
    assert analysis.row(2).predictions.tolist() == ["churn"]
    assert model.calls == analysis.usage()["prediction_calls"] == 1
    assert analysis.usage()["rows_scored"] == 3
    one = analysis.row(1)
    one.what_if({"x": 4})
    one.what_if({"x": 4})
    assert analysis.usage()["cache_hits"] == 1
    assert model.calls == 2


def test_batch_and_row_edits_reuse_scores_without_reusing_validations(table):
    model = Classifier().fit(table, ["stay", "churn", "stay"])
    batch = Explainer(model).analyze(table, class_label="churn")
    first = batch.what_if({"x": 4})
    first.predictions.iloc[:, 0] = 0
    assert batch.row(2).what_if({"x": 4}).prediction == pytest.approx(0.4)
    response = batch.feature_response("x", [4, 5])
    assert response.average.iloc[0] == pytest.approx(0.4)
    assert model.calls == 3
    batch.row(1).what_if({"x": 6})
    assert batch.what_if({"x": 6}).predictions.iat[0, 0] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="rejected"):
        batch.what_if({"x": 6}, validate_edit=lambda rows: rows.x.lt(3))
    assert model.calls == 4
    assert batch.row(0, class_label="stay").what_if({"x": 4}).prediction == pytest.approx(0.6)
    assert model.calls == 5


def test_context_reuses_fit_and_copies_inputs(table):
    labels = pd.Series([1, 2, 3], index=table.index)
    model = Regressor().fit(table, labels)
    explainer = Explainer(model, context=(table, labels))
    analysis = explainer.analyze(table.iloc[[0]])
    assert analysis.predictions.tolist() == [3]
    assert analysis.probabilities is None
    assert analysis.usage()["subset_fits"] == 0
    labels[:] = 99
    table["x"] = 0
    assert analysis.feature_response("x").result.value.tolist() == [1, 3, 8]
    assert analysis.context_sensitivity([0]).result.removals.prediction.tolist() == [3.5]
    assert analysis.usage()["subset_fits"] == 1
    assert model.fits == 1
    assert model.offset == 2


def test_counted_context_uses_original_positions(table):
    class Weighted(Regressor):
        def fit(self, X, y, sample_count=None):
            super().fit(X, y)
            self.offset = np.average(y, weights=sample_count)
            return self

    model = Weighted(max_context=2).fit(table, [1, 2, 3], [0, 1, 3])
    counts = np.array([0, 1, 3])
    analysis = Explainer(model, context=(table, [1, 2, 3]), sample_count=counts).analyze(table.iloc[[1]])
    counts[:] = 0
    assert analysis.prediction == 5.75
    with pytest.raises(ValueError, match="positions"):
        analysis.context_sensitivity([0])
    assert analysis.context_sensitivity([1]).result.removals.prediction.tolist() == [6]
    assert model.fits == 1

    counts = [3, 1, 2]
    model = Weighted().fit(table, [1, 2, 3], counts)
    analysis = Explainer(model, context=(table, [1, 2, 3]), sample_count=counts).analyze(table.iloc[[0]])
    assert analysis.context_sensitivity([2]).result.removals.prediction.tolist() == [2.25]


def test_borrowed_context_validation(table):
    labels = ["stay", "churn", "stay"]
    model = Classifier().fit(table, labels)
    with pytest.raises(ValueError, match="fitted"):
        Explainer(Classifier(), context=(table, labels))
    with pytest.raises(ValueError, match="either"):
        Explainer(model, table, labels, context=(table, labels))
    with pytest.raises(ValueError, match="context"):
        Explainer(model, context=(table,))
    with pytest.raises(ValueError, match="columns"):
        Explainer(model, context=(table[["z", "x"]], labels))
    with pytest.raises(ValueError, match="classes"):
        Explainer(model, context=(table, ["unknown"] * 3))
    with pytest.raises(ValueError, match="index"):
        Explainer(model, context=(table, pd.Series(labels)))
    for counts in ([1, 2], [-1, 1, 2], [0, 0, 0], [0.1, 1, 2]):
        with pytest.raises(ValueError, match="sample_count"):
            Explainer(model, context=(table, labels), sample_count=counts)
    with pytest.raises(ValueError, match="context"):
        Explainer(model, sample_count=[1, 1, 1])
    model.max_context = 2
    with pytest.raises(ValueError, match="max_context"):
        Explainer(model, context=(table, labels))
    assert model.calls == 0
    assert Explainer(model).analyze(table).row(0).class_label == "stay"


def test_analyze_with_context_never_fits_before_row_removal(table, monkeypatch):
    labels = ["stay", "churn", "stay"]
    model = Classifier().fit(table, labels)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Creating a session must reuse the fitted classifier.")

    monkeypatch.setattr(Classifier, "fit", unexpected_fit)
    analysis = Explainer(model, context=(table, labels)).analyze(table)
    assert model.calls == 1
    assert analysis.row(1).class_label == "stay"
    assert analysis.row(2).what_if({"x": 5}).result.prediction == pytest.approx(0.5)
    assert model.calls == 2


def test_reference_is_independent_of_context_and_has_no_exported_rows(table):
    y = [1, 2, 3]
    model = Regressor().fit(table, y)
    ref = table.iloc[[0, 1]][["z", "x"]].copy()
    exp = Explainer(model, context=(table, y), reference=ref, reference_name="Cohort </script>")
    ref["x"] = 100
    a = exp.analyze(table.iloc[[2]])
    fx = a.feature_effects()
    assert fx.prediction == 10 and fx.baseline == 4
    assert fx.reference.kind == "cohort" and fx.reference.size == 2
    assert fx.n_evaluations == 7 and fx.n_permutations == 128
    assert a.dashboard()._data["reference"] == fx.to_dict()["reference"]
    assert "Cohort </script>" not in a.dashboard().to_html()
    assert a.usage()["verification_fits"] == 0
    row = table.iloc[[0]]
    example = Explainer(model, reference=row).analyze(row).feature_effects()
    assert example.reference.kind == "example" and example.baseline == 3
    for supplied, kind, baseline in [("missing", "missing", 2), (None, "training", 6)]:
        fx = Explainer(model, context=(table, y), reference=supplied).analyze(row).feature_effects()
        assert fx.reference.kind == kind
        assert fx.baseline == baseline
    with pytest.raises(ValueError, match="shapley"):
        exp.analyze(row, shapley=FeatureShapley(masker="missing"))
    for bad in [row[["z"]], table.iloc[:0], "other"]:
        with pytest.raises(ValueError, match="(?i)reference"):
            Explainer(model, reference=bad)


def test_replay_with_original_shape_only_for_small_drift(table):
    class Sensitive(Classifier):
        drift = 2e-7

        def predict_proba(self, X):
            p = super().predict_proba(X)
            if X.isna().any().any():
                p[:, 0] += self.drift
                p[:, 1] -= self.drift
            return p

    clf = Sensitive().fit(table, ["stay", "churn", "stay"])
    view = Explainer(clf).analyze(table, class_label="churn").row(0)
    effects = view.feature_effects()
    assert effects.prediction == view.prediction
    assert effects.baseline + effects.contributions.sum() == pytest.approx(view.prediction)
    assert effects.n_evaluations == 4 + len(table)
    assert view.usage()["replay_checks"] == 1
    clf.drift = 0.05
    changed = Explainer(clf).analyze(table, class_label="churn").row(0)
    with pytest.raises(ValueError, match="reproduce"):
        changed.feature_effects()
    assert "feature_effects" not in changed.to_dict()


def test_context_check_is_lazy_shared_and_retryable(table):
    model = Regressor().fit(table, [1, 2, 3])
    wrong = Explainer(model, context=(table, [1, 3, 9])).analyze(table)
    assert wrong.usage()["verification_fits"] == 0
    for method in (
        wrong.row(0).context_sensitivity,
        lambda: wrong.row(1).context_sensitivity(top_k=1),
    ):
        with pytest.raises(ValueError, match="Context replay"):
            method()
    assert wrong.usage()["subset_fits"] == 0
    assert wrong.usage()["verification_fits"] == 2
    assert wrong.row(0).what_if({"x": 4}).prediction == 6
    valid = Explainer(model, context=(table, [1, 2, 3])).analyze(table)
    valid.row(0).context_sensitivity([0])
    valid.row(1).context_sensitivity([2])
    assert valid.usage()["verification_fits"] == 1
    assert valid.usage()["subset_fits"] == 2
    assert model.fits == 1


def test_context_ranking_and_check_bounds_on_borrowed_model():
    X = pd.DataFrame({"x": range(11)})
    y = [0] * 10 + [99]
    model = Regressor().fit(X, y)
    batch = Explainer(model, context=(X, y)).analyze(X.iloc[:2])
    row = batch.row(0)
    before = row.usage()
    expected = row.estimate_cost("context_sensitivity", top_k=8)
    assert expected["verification_fits"] == 1
    assert expected["subset_fits"] == 11
    result = row.context_sensitivity(top_k=8)
    assert result.search_complete and len(result.changes) == 8
    assert result.changes.index[0] == 10
    assert result.changes.iloc[0] == -9
    for key in expected:
        assert row.usage()[key] - before[key] == expected[key]
    assert model.fits == 1
    assert row.estimate_cost("context_sensitivity", row_positions=[10])["subset_fits"] == 0
    assert batch.row(1).estimate_cost("context_sensitivity")["verification_fits"] == 0
    assert batch.row(1).estimate_cost("context_sensitivity")["subset_fits"] == 11


def test_context_threshold_and_invalid_class_removal(table):
    labels = ["stay", "churn", "stay"]
    model = Classifier().fit(table, labels)
    one = Explainer(model, context=(table, labels)).analyze(table.iloc[[0]], class_label="churn")
    for threshold in [True, float("nan"), -0.01, 1.1]:
        with pytest.raises(ValueError, match="threshold"):
            one.context_sensitivity(threshold=threshold)
    assert one.usage()["verification_fits"] == 0
    result = one.context_sensitivity(threshold=0.5)
    assert result.threshold_crossings == 0
    assert result.n_invalid_rows == 1 and not result.search_complete
    assert pd.isna(result.removals.crossed_threshold.iat[1])
    assert result.prediction_range == pytest.approx((0.1, 0.1))
