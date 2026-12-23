"""Compare a grid and named scenarios with two different retained contexts."""

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import analyze


class DemoRegressor:
    task = "regression"

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(rows):
            return offset + rows["temperature"] * rows["pressure"]

        return predict


if __name__ == "__main__":
    history = pd.DataFrame({"temperature": [0, 4, 8, 10], "pressure": [2, 2, 3, 3]})
    queries = pd.DataFrame({"temperature": [1, 9], "pressure": [2, 3]}, index=["A", "B"])
    predictor = Predictor(
        backend=DemoRegressor(), context_policy=NearestContext(2, similarity_columns=["temperature"])
    ).fit(history, pd.Series([1, 3, 11, 13]))
    run = predictor.predict_with_context(queries, retain_for_explanation=True)

    analysis = analyze(run)
    curve = analysis.feature_response("temperature", [1, 5, 9]).result
    print("Individual responses", curve.individual)
    print("Mean response", curve.average)

    grid = {"temperature": [1, 5, 9], "pressure": [2, 3]}
    surface = analysis.feature_response(grid).result
    print("Joint response", surface.average.unstack("pressure"))

    edits = {"temperature only": {"temperature": 5}, "both": {"temperature": 5, "pressure": 2}}
    scenarios = analysis.what_if(edits).result
    print("Scenario changes", scenarios.changes)
    assert scenarios.changes["both"].tolist() == [8, -17]
    assert surface.average.loc[5, 2] == 17

    # Inspect the second prediction using its original context.
    b = analysis.row(1)
    print("Original prediction for B", b.prediction)
    print("Default grid for B", b.feature_response("temperature").result)
    pd.testing.assert_frame_equal(b.what_if(edits).result.changes, scenarios.changes.iloc[[1]])

    # In a notebook, display analysis.dashboard() to compare A and B interactively.
