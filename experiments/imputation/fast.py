"""Matched OpenML-10 batched Causilo replay, retaining weights across tables."""

import hashlib

import numpy as np
import pandas as pd
from tabsil_train.benchmarks.unsupervised import impute as api

from .adapter import CalibratedBatch, ColumnBatch
from .common import measure, record


def main(calibrated=False):
    model = CalibratedBatch() if calibrated else ColumnBatch()
    for name in api.TABLES:
        try:
            data, cats, _ = api.load(name)
            for seed in range(3):
                for rate in [10, 30, 50]:
                    truth, mask = api.make_split(name, data, rate / 100, seed)
                    x = pd.DataFrame(
                        np.where(mask, np.nan, truth), columns=[f"x{i}" for i in range(truth.shape[1])]
                    )
                    for j in cats:
                        x[f"x{j}"] = x[f"x{j}"].astype("category")
                    if calibrated:

                        def calibration(run):
                            scores = {}
                            for label, pred in model.predict(run, x, cats).items():
                                np.testing.assert_array_equal(pred[~mask], truth[~mask])
                                if not np.isfinite(pred).all():
                                    raise ValueError("Incomplete reconstruction")
                                s = api.score(truth, pred, mask, cats)
                                scores[label] = {
                                    k: v if np.isfinite(v) else None
                                    for k, v in s.items()
                                    if k != "columns"
                                }
                            return dict(variants=scores)

                        measure(
                            dict(
                                dataset=name,
                                shift=f"openml{rate}",
                                seed=seed,
                                method="calibration",
                                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                                table=hashlib.sha256(truth.tobytes()).hexdigest(),
                            ),
                            calibration,
                        )
                        continue
                    for members in (1, 8):

                        def score(run):
                            pred = model.predict(run, x, cats, members).to_numpy(float)
                            np.testing.assert_array_equal(pred[~mask], truth[~mask])
                            if not np.isfinite(pred).all():
                                raise ValueError("Incomplete reconstruction")
                            s = api.score(truth, pred, mask, cats)
                            return {
                                k: v if np.isfinite(v) else None for k, v in s.items() if k != "columns"
                            }

                        measure(
                            dict(
                                dataset=name,
                                shift=f"openml{rate}",
                                seed=seed,
                                method=f"batch{members}",
                                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                                table=hashlib.sha256(truth.tobytes()).hexdigest(),
                            ),
                            score,
                        )
        except Exception as e:
            record(dataset=name, error=str(e)[:240])


if __name__ == "__main__":
    import sys

    main("--calibration" in sys.argv)
