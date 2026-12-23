"""Compare attribution estimates with exact Auto MPG contributions on CPU."""

from time import perf_counter

import numpy as np
import pandas as pd
from causilo import CausiloRegressor
from real_tables import load_case

from causilo_explainer import Explainer, FeatureShapley


def main():
    X, y, queries = load_case("small")
    model = CausiloRegressor(mode="light", device="cpu").fit(X, y)
    reference = X.sample(n=16, random_state=0)
    batch = Explainer(model, reference=reference).analyze(queries)
    exact = Explainer(model).analyze(
        queries,
        shapley=FeatureShapley(masker="background", background=reference, estimator="exact"),
    )

    measurements = []
    for i in range(len(queries)):
        truth = exact.row(i).feature_effects()
        one = batch.row(i)
        for quality in (None, "fast", "balanced", "high"):
            start = perf_counter()
            effects = one.feature_effects(quality=quality)
            elapsed = perf_counter() - start
            np.testing.assert_allclose(effects.baseline + effects.contributions.sum(), truth.prediction)
            error_mpg = (effects.contributions - truth.contributions).abs()
            measurements.append(
                {
                    "method": quality or "default",
                    "rows_scored": effects.n_evaluations,
                    "seconds": elapsed,
                    "mae_mpg": error_mpg.mean(),
                    "max_error_mpg": error_mpg.max(),
                    "top_feature_matches": effects.contributions.abs().idxmax()
                    == truth.contributions.abs().idxmax(),
                }
            )
    results = (
        pd.DataFrame(measurements)
        .groupby("method", sort=False)
        .agg(
            {
                "rows_scored": "sum",
                "seconds": "sum",
                "mae_mpg": "mean",
                "max_error_mpg": "max",
                "top_feature_matches": "sum",
            }
        )
    )
    print(results.round(4).to_string())


if __name__ == "__main__":
    main()
