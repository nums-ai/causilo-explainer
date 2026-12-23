"""Check aggregation, group alignment, pair replays and budget accounting."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from causilo_explainer import GlobalEffects
from causilo_explainer.analysis import analyze

from ._fixtures import Fit
from .test_results import session


class Product:
    task = "regression"

    def prepare(self, X, y):
        return lambda q: q.x * q.y + 2 * q.z


def batch(n=4, width=3):
    q = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, -2, 1, 0], "z": [1, 1, 0, 0]}, index=[4, 4, 3, 3])
    q = pd.concat([q] * (n // 4 + 1)).iloc[:n].assign(**{f"f{i}": 0 for i in range(width - 3)})
    X = pd.DataFrame(np.zeros((1, width)), columns=q.columns)
    run = Fit(Product()).fit(X, pd.Series([0])).run(q)
    return analyze(replace(run, predict=run.usage.measure(run.predict)))


def test_grouped_exact_explanations_duplicate_index_and_aggregate_privacy():
    b = batch()
    groups = pd.Series(["regular", "regular", None, "</script>"], index=[4, 4, 3, 3])
    pairs = [("x", "y"), ("z", "x")]
    result = b.global_effects(groupby=groups, quality="fast", interactions=pairs)
    assert isinstance(result, GlobalEffects) and result.n_queries == 4
    assert result.positions == (0, 1, 2, 3) and result.individual.index.tolist() == [4, 4, 3, 3]
    np.testing.assert_allclose(result.individual.sum(axis=1), b.scores)
    np.testing.assert_allclose(result.individual.x, [0.5, -2, 1.5, 0])
    tab = result.summary.set_index("feature")
    assert tab.loc["x", "mean_abs_contribution"] == 1
    assert tab.loc["x", "mean_contribution"] == 0
    assert tab.loc["x", "positive_fraction"] == 0.5
    assert len(result.to_dataframe()) == 9
    assert result.by_group.group.isna().sum() == 3
    assert result.interactions.mean_abs_interaction.tolist() == [2, 0]
    assert result.interactions.mean_interaction.tolist() == [0, 0]
    assert result.interactions_by_group.iloc[0].mean_interaction == -1.5
    dist = result.distribution("x")
    assert dist.value.tolist() == [1, 2, 3, 4]
    assert dist.group.tolist() == groups.tolist()
    assert dist.query_position.tolist() == [0, 1, 2, 3]
    dist.iloc[0, 1] = -1
    assert result.distribution("x").value.iat[0] == 1
    assert "_observed" not in json.loads(result.to_json())
    assert b.usage()["prediction_calls"] == 4
    assert (
        b.estimate_cost("global_effects", quality="fast", interactions=[("y", "z")])["rows_scored"] == 0
    )
    result.individual.loc[4, "x"] = 123
    np.testing.assert_allclose(b.row(1).feature_effects(quality="fast").contributions, [-2, -2, 2])
    assert b.usage()["prediction_calls"] == 4
    assert b.to_dict()["global_effects"]["individual"]["data"][0][0] == 0.5
    assert result.plot()._data["globalEffects"]["groups"][3]["name"] == "</script>"
    assert '"</script>"' not in result.to_html()
    assert r"\u003c/script>" in result.to_html()


def test_sample_bound_interaction_reuse_and_row_consistency():
    b = batch(55, width=12)
    params = dict(quality="balanced", max_samples=5, random_state=7, interactions=[("x", "y")])
    bound = b.estimate_cost("global_effects", **params)
    with pytest.raises(ValueError, match="max_scored_rows"):
        b.global_effects(**params, max_scored_rows=bound["rows_scored"] - 1)
    assert not b.usage()["prediction_calls"]
    result = b.global_effects(**params, groupby="z", max_scored_rows=bound["rows_scored"])
    assert len(result.positions) == 5
    assert result.positions == tuple(sorted(np.random.default_rng(7).choice(55, 5, replace=False)))
    for key in bound:
        assert b.usage()[key] <= bound[key]
    expected = result.distribution("x").value * result.distribution("y").value
    assert result.interactions.iloc[0].mean_interaction == pytest.approx(expected.mean())
    np.testing.assert_allclose(result.individual.sum(axis=1), b.scores.iloc[list(result.positions)])
    assert b.estimate_cost("global_effects", **params)["rows_scored"] == 0
    calls = b.usage()["prediction_calls"]
    b.global_effects(**params, max_scored_rows=0)
    assert b.usage()["prediction_calls"] == calls
    other = b.global_effects(**{**params, "interactions": [("x", "y"), ("z", "x")]})
    assert other.interactions.iloc[-1].mean_abs_interaction == 0
    assert b.usage()["prediction_calls"] == calls + 5
    assert b.row(3).global_effects().positions == (3,)


def test_common_class_and_inputs_checked_before_inference():
    classification = session(True)
    with pytest.raises(ValueError, match="class_label"):
        classification.global_effects()
    row = classification.row(0, class_label="churn")
    assert row.global_effects().class_label == "churn"
    b = batch()
    for settings in [
        {"groupby": pd.Series([1, 2, 3, 4])},
        {"groupby": "unknown"},
        {"max_samples": True},
        {"random_state": -1},
        {"interactions": ["xy"]},
        {"interactions": [("x", "x")]},
        {"interactions": [("x", "y"), ("y", "x")]},
        {"interactions": [("x", "unknown")]},
    ]:
        with pytest.raises(ValueError):
            b.global_effects(**settings)
    assert b.usage()["prediction_calls"] == 0
