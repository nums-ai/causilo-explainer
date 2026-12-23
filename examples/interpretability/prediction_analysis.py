"""Ask five questions about one prediction using a small offline model."""

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import analyze


class DemoRegressor:
    task = "regression"

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(rows):
            return offset + 2 * rows["temperature"] - rows["pressure"]

        return predict


if __name__ == "__main__":
    history = pd.DataFrame({"temperature": [2, 3, 4, 9], "pressure": [1, 1, 2, 2]})
    labels = pd.Series([1, 2, 5, 9])
    query = pd.DataFrame({"temperature": [3], "pressure": [1]})
    predictor = Predictor(
        backend=DemoRegressor(), context_policy=NearestContext(3, similarity_columns=["temperature"])
    ).fit(history, labels)
    run = predictor.predict_with_context(query, retain_for_explanation=True)

    analysis = analyze(run)
    print("Which inputs contributed?", analysis.feature_effects().result.contributions)
    print("Which examples mattered?", analysis.context_effects().result.removals)
    print("How does temperature affect the score?", analysis.feature_response("temperature").result)

    scenario = analysis.what_if({"temperature": 4, "pressure": 2})
    print("What if both change?", scenario.result.changes)
    search = analysis.counterfactuals(
        target=9, direction="at_least", features=["temperature", "pressure"]
    )
    print("Which edits reach 9?", search.result.candidates)

    # Display analysis.dashboard() in a notebook or save the snapshot as HTML.
    dashboard = analysis.dashboard()
