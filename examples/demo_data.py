"""Refresh the Pages examples locally using only public, synthetic inputs."""

import json
from pathlib import Path

from classification import churn_dashboard
from regression import rentals_example
from segments import segment_example


def write(name, dashboard):
    path = Path(__file__).resolve().parents[1] / "docs" / "data" / f"{name}.json"
    path.write_text(json.dumps(dashboard._data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write("classification", churn_dashboard())
    day = rentals_example().row(1)
    day.feature_effects()
    day.feature_response("temperature", [12, 15, 18, 21, 24, 27, 30])
    day.feature_response("rain", [0, 1])
    day.what_if(
        {
            "Dry day": {"rain": 0},
            "Warmer": {"temperature": 27},
            "Warm and dry": {"temperature": 27, "rain": 0},
        }
    )
    day.counterfactuals(
        target=45, direction="at_least", allowed_values={"rain": [0], "temperature": [18, 21, 27, 30]}
    )
    write("regression", day.dashboard())
    write("segments", segment_example().dashboard())
