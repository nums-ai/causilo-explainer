"""Explore one churn probability and save an interactive HTML dashboard."""

import pandas as pd
from causilo import CausiloClassifier

from causilo_explainer import Explainer, PredictionAnalysis


def churn_example() -> PredictionAnalysis:
    X = pd.DataFrame(
        {
            "visits": [1, 2, 4, 7, 9, 11, 14, 17, 20, 9, 10, 2],
            "tickets": [4, 1, 3, 3, 2, 2, 1, 1, 0, 5, 1, 1],
        }
    )
    y = (2 * X.tickets > X.visits).map({True: "churn", False: "stay"})
    customer = pd.DataFrame({"visits": [3], "tickets": [4]})

    model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
    explainer = Explainer(model, context=(X, y))
    return explainer.analyze(customer, class_label="churn")


if __name__ == "__main__":
    analysis = churn_example()
    print(f"Predicted churn probability: {analysis.prediction:.1%}")
    print(analysis.feature_effects().result.contributions)
    print(analysis.context_effects([0, 1, 2]).result.removals)
    print(analysis.feature_response("visits", [3, 5, 7, 9]).result)

    scenarios = analysis.what_if(
        {
            "More visits": {"visits": 7},
            "Fewer tickets": {"tickets": 1},
            "Both": {"visits": 7, "tickets": 1},
        }
    )
    print(scenarios.result.changes)
    search = analysis.counterfactuals(
        target=0.4,
        direction="at_most",
        allowed_values={"visits": [5, 7, 9], "tickets": [1, 2]},
    )
    print(search.result.candidates)
    print(analysis.usage())
    print(analysis.dashboard().save_html("churn.html"))
