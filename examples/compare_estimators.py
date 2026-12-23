"""Compare attribution estimates with an exact synthetic reference on CPU."""

from time import perf_counter

import numpy as np
import pandas as pd
from causilo import CausiloClassifier

from causilo_explainer import Explainer, FeatureShapley


def main():
    rng = np.random.default_rng(40)
    rows = pd.DataFrame(rng.normal(size=(67, 8)), columns=[f"x{i}" for i in range(8)])
    X, queries = rows.iloc[:64], rows.iloc[64:]
    y = (X.x0 + 0.75 * X.x1 - 0.6 * X.x2 + 0.4 * X.x3 * X.x4 > 0).astype(int)
    model = CausiloClassifier(mode="light", device="cpu").fit(X, y)
    reference = X.sample(n=16, random_state=0)
    batch = Explainer(model, reference=reference).analyze(queries, class_label=1)
    exact = Explainer(model).analyze(
        queries,
        class_label=1,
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
            error_pp = (effects.contributions - truth.contributions).abs() * 100
            measurements.append(
                {
                    "method": quality or "default",
                    "rows_scored": effects.n_evaluations,
                    "seconds": elapsed,
                    "mae_pp": error_pp.mean(),
                    "max_error_pp": error_pp.max(),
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
                "mae_pp": "mean",
                "max_error_pp": "max",
                "top_feature_matches": "sum",
            }
        )
    )
    print(results.round(4).to_string())


if __name__ == "__main__":
    main()
