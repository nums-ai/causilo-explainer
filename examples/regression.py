"""Compare rows of an already fitted Causilo regressor without refitting."""

import pandas as pd
from causilo import CausiloRegressor

from causilo_explainer import Explainer, PartialDependence


def rentals_example():
    X = pd.DataFrame(
        {
            "temperature": [8, 10, 12, 15, 16, 18, 20, 22, 23, 27, 28, 30],
            "rain": [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0],
        }
    )
    rentals = pd.Series([15, 9, 24, 30, 19, 22, 40, 44, 29, 52, 33, 58])
    days = pd.DataFrame({"temperature": [18, 24], "rain": [0, 1]}, index=["Mon", "Tue"])

    model = CausiloRegressor(mode="light", device="cpu").fit(X, rentals)
    analysis = Explainer(model).analyze(days)
    return analysis


if __name__ == "__main__":
    analysis = rentals_example()
    print(analysis.predictions)

    response = analysis.feature_response("temperature", [15, 20, 25])
    assert isinstance(response, PartialDependence)
    print(response.average)
    print(response.individual)
    scenario = analysis.what_if({"rain": 0})
    print(scenario.to_dataframe())
    print(analysis.dashboard().save_html("rentals.html"))

    tuesday = analysis.row(1)
    print(tuesday.feature_effects().contributions)
    print(tuesday.to_json(indent=2))
    print(analysis.usage())
