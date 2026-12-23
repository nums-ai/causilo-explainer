"""Analytic checks of the reference, sampling distribution, budgets and row caches."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from causilo_explainer import FeatureShapley
from causilo_explainer.analysis import analyze

from ._fixtures import Fit


class Quadratic:
    task = "regression"

    def prepare(self, X, y):
        def predict(q):
            return q.a + 2 * q.b + q.a * q.c

        return predict


def data(width=8):
    X = pd.DataFrame({"a": [2.0, 4.0, 8.0], "b": [1.0, 2.0, 3.0], "c": [0.0, 1.0, 2.0]})
    extras = {f"empty_{i}": 0.0 for i in range(width - 3)}
    X = X.assign(**extras)
    return X, pd.Series([0, 1, 1])


def measured(run):
    return replace(run, predict=run.usage.measure(run.predict))


@pytest.mark.parametrize("quality", ["fast", "balanced", "high"])
def test_paired_estimator_gives_exact_bilinear_attribution_and_stops(quality):
    X, y = data(10)
    X = pd.concat([X, X], ignore_index=True)
    y = pd.concat([y, y], ignore_index=True)
    run = measured(Fit(Quadratic()).fit(X, y).run(X))
    batch = analyze(run)
    a = batch.row(2)
    bound = a.estimate_cost("feature_effects", quality=quality)
    assert a.usage()["prediction_calls"] == 0
    with pytest.raises(ValueError, match="max_scored_rows"):
        a.feature_effects(quality=quality, max_scored_rows=bound["rows_scored"] - 1)
    assert a.usage()["prediction_calls"] == 0
    effects = a.feature_effects(quality=quality, max_scored_rows=bound["rows_scored"])
    assert effects.estimator == "paired" and effects.stopped_early
    assert effects.n_permutations == 2 * len(X) * 4
    np.testing.assert_allclose(effects.standard_errors, 0, atol=1e-12)
    assert effects.n_evaluations == a.usage()["rows_scored"] <= bound["rows_scored"]
    assert a.usage()["prediction_calls"] <= bound["prediction_calls"]
    exact = (
        analyze(run, explainer=FeatureShapley(masker="background", background=X, estimator="exact"))
        .row(2)
        .feature_effects()
    )
    np.testing.assert_allclose(effects.contributions, exact.contributions, atol=1e-12)
    assert effects.baseline == pytest.approx(exact.baseline)
    effects.contributions.iloc[0] = -100
    other_view = batch.row(2)
    assert "feature_effects" not in other_view.to_dict()
    assert other_view.estimate_cost("feature_effects", quality=quality)["rows_scored"] == 0
    replay = other_view.feature_effects(quality=quality, max_scored_rows=0)
    assert replay.contributions.iloc[0] != -100
    assert a.estimate_cost("feature_effects")["rows_scored"] > 0


def test_wide_mask_fidelity_and_reproducible_uncertainty():
    class Product:
        task = "regression"

        def prepare(self, X, y):
            return lambda q: q.a * q.b * q.c + q.empty_63

    X, y = data(70)
    run = Fit(Product()).fit(X, y).run(X.iloc[[2]])
    a = analyze(run).feature_effects(quality="balanced")
    b = analyze(run).feature_effects(quality="balanced")
    pd.testing.assert_series_equal(a.contributions, b.contributions)
    assert a.standard_errors.max() > 0
    assert a.baseline + a.contributions.sum() == pytest.approx(a.prediction)
    np.testing.assert_allclose(a.contributions.iloc[3:], 0, atol=1e-12)


def test_small_presets_use_exact_and_never_override_custom_settings():
    X, y = data(3)
    run = Fit(Quadratic()).fit(X, y).run(X.iloc[[1]])
    result = analyze(run).feature_effects(quality="fast")
    assert result.estimator == "exact"
    assert result.quality == "fast"
    assert result.n_permutations is None and result.standard_errors is None
    with pytest.raises(ValueError, match="quality"):
        analyze(run).feature_effects(quality="unknown")
    with pytest.raises(ValueError, match="quality"):
        analyze(run, explainer=FeatureShapley(masker="missing")).feature_effects(quality="high")
    with pytest.raises(ValueError, match="max_scored_rows"):
        analyze(run).feature_effects(max_scored_rows=True)
    with pytest.raises(ValueError, match="Unknown analysis"):
        analyze(run).estimate_cost("absent")


def test_class_specific_caches_and_paired_empty_input_baseline():
    class Classifier:
        task = "classification"

        def prepare(self, X, y):
            class Model:
                def predict_proba(self, q):
                    p = q.a.fillna(0) / 10
                    return pd.DataFrame({0: 1 - p, 1: p})

            return Model()

    X, y = data(12)
    run = measured(replace(Fit(Classifier()).fit(X, y).run(X), context=None))
    batch = analyze(run, class_label=1)
    one = batch.row(1)
    a = one.feature_effects(quality="balanced")
    assert a.baseline == 0 and a.contributions.a == pytest.approx(0.4)
    opposite = batch.row(1, class_label=0).feature_effects(quality="balanced")
    assert opposite.baseline == 1 and opposite.contributions.a == pytest.approx(-0.4)
    assert one.estimate_cost("feature_response", max_evaluations=3)["rows_scored"] == 9
    one.what_if({"a": 3})
    n = one.usage()["prediction_calls"]
    assert batch.row(1).what_if({"a": 3}).prediction == pytest.approx(0.3)
    assert one.usage()["prediction_calls"] == n
    assert batch.row(1, class_label=0).what_if({"a": 3}).prediction == pytest.approx(0.7)
    assert one.usage()["prediction_calls"] == n + 1
