"""Matched OpenML-10 batched Causilo replay, retaining weights across tables."""

import hashlib

import numpy as np
import pandas as pd
from tabsil_train.benchmarks.unsupervised import impute as api

from .adapter import CalibratedBatch, ColumnBatch
from .common import measure, record
from .donors import match


def ablate(run, model, x, cats):
    table = x.to_numpy(float)
    donor = match(table, validate=True)
    first = model.predict(run, x, cats, 4).to_numpy(float)
    capped = model.predict(run, x, cats, 4, limit=1024).to_numpy(float)
    second = model.predict(run, x, cats, 4, limit=1024, seed=43).to_numpy(float)
    third = model.predict(run, x, cats, 4, limit=1024, seed=44).to_numpy(float)
    refined = capped.copy()
    for j in range(x.shape[1]):
        if j in cats:
            use = second[:, j] == third[:, j]
            refined[use, j] = second[use, j]
        else:
            use = np.abs(capped[:, j] - second[:, j]) > 0.1 * np.nanstd(table[:, j])
            refined[use, j] = (capped[use, j] + second[use, j] + third[use, j]) / 3
    return dict(
        batch4=first,
        context=capped,
        refine=refined,
        donor=np.where(np.isfinite(donor), donor, first),
        donor_refined=np.where(np.isfinite(donor), donor, refined),
    )


def representations(run, model, x, cats):
    from .features import consensus

    results = {
        name: model.predict(run, x, cats, 4, representation=name).to_numpy(float)
        for name in ("nominal", "rank", "robust", "ratio")
    }
    results["consensus"] = consensus(list(results.values()), x, cats)
    donors = match(x.to_numpy(float), validate=True)
    results["consensus_match"] = np.where(np.isfinite(donors), donors, results["consensus"])
    return results


def linked(run, model, x, cats):
    import os

    from .links import refine

    base = model.predict(run, x, cats, 4).to_numpy(float)
    return refine(x.to_numpy(float), base, cats, os.environ.get("IMPUTE_DEVICE", "cuda"))


def parallel(run, model, x, cats):
    import os

    from .peer import train

    peer = train(x.to_numpy(float), cats, os.environ.get("IMPUTE_DEVICE", "cuda"))
    return model.predict(run, x, cats, peer=peer)


def main(calibrated=False, ablation=False, features=False, links=False, peer=False):
    model = CalibratedBatch() if calibrated or peer else ColumnBatch()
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
                    if calibrated or ablation or features or links or peer:

                        def calibration(run):
                            scores = {}
                            variants = (
                                parallel(run, model, x, cats)
                                if peer
                                else linked(run, model, x, cats)
                                if links
                                else representations(run, model, x, cats)
                                if features
                                else (
                                    ablate(run, model, x, cats)
                                    if ablation
                                    else model.predict(run, x, cats)
                                )
                            )
                            for label, pred in variants.items():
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
                                method="peer"
                                if peer
                                else "links"
                                if links
                                else "features"
                                if features
                                else ("ablation" if ablation else "calibration"),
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

    main(
        "--calibration" in sys.argv,
        "--ablation" in sys.argv,
        "--features" in sys.argv,
        "--links" in sys.argv,
        "--peer" in sys.argv,
    )
