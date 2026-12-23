"""Inspect churn predictions as Python data, JSON and an interactive dashboard."""

import pandas as pd
from causilo import CausiloClassifier

from causilo_explainer import Explainer, PredictionAnalysis


def fitted_churn():
    X = pd.DataFrame(
        {
            "visits": [1, 2, 4, 7, 9, 11, 14, 17, 20, 9, 10, 2],
            "tickets": [4, 1, 3, 3, 2, 2, 1, 1, 0, 5, 1, 1],
        }
    )
    y = (2 * X.tickets > X.visits).map({True: "churn", False: "stay"})
    model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
    return model, X, y


def churn_example() -> PredictionAnalysis:
    model, X, y = fitted_churn()
    customer = pd.DataFrame({"visits": [3], "tickets": [4]})
    explainer = Explainer(model, context=(X, y))
    return explainer.analyze(customer, class_label="churn")


def churn_dashboard():
    analysis = churn_example()
    print(f"Predicted churn probability: {analysis.prediction:.1%}")
    effects = analysis.feature_effects()
    print(effects.to_dataframe())
    print(effects.to_json(indent=2))
    sensitivity = analysis.context_sensitivity([0, 1, 2], threshold=0.5)
    print(sensitivity.prediction_range, sensitivity.max_abs_change)
    print(sensitivity.threshold_crossings, sensitivity.n_rows_checked)
    print(sensitivity.to_dataframe())
    print(analysis.feature_response("visits", [3, 5, 7, 9]).to_dataframe())

    analysis.feature_response("tickets", [1, 2, 3, 4, 5])
    scenarios = analysis.what_if(
        {
            "More visits": {"visits": 7},
            "Fewer tickets": {"tickets": 1},
            "Both": {"visits": 7, "tickets": 1},
        }
    )
    print(scenarios.changes)
    search = analysis.counterfactuals(
        target=0.4,
        direction="at_most",
        allowed_values={"visits": [5, 7, 9], "tickets": [1, 2]},
    )
    print(search.candidates)
    print(analysis.to_dict()["usage"])
    return analysis.dashboard(
        context_labels={
            0: "1 visit · 4 tickets",
            1: "2 visits · 1 ticket",
            2: "4 visits · 3 tickets",
        }
    )


if __name__ == "__main__":
    print(churn_dashboard().save_html("churn.html"))
