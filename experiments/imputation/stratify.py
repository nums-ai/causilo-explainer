"""OpenML development. Fit contexts specialized to available high-signal features."""

import hashlib
import time

import numpy as np
import pandas as pd

from .common import measure, record


def partitions(a, b, y, discrete):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    forest = ExtraTreesClassifier if discrete else ExtraTreesRegressor
    if a.shape[1] > 1 and len(b) >= 16:
        values = np.nan_to_num(a.to_numpy(float), nan=-1)
        importance = (
            forest(n_estimators=12, max_depth=5, random_state=42).fit(values, y).feature_importances_
        )
        for j in np.argsort(-importance)[:2]:
            c = a.columns[j]
            use = b[c].isna()
            if importance[j] >= 0.1 and use.sum() >= 8:
                yield a.drop(columns=c), b.loc[use].drop(columns=c)
                if (~use).any():
                    yield a, b.loc[~use]
                return
    yield a, b


def reconstruct(run, x, cats, cache):
    from causilo import CausiloClassifier, CausiloRegressor

    out = x.to_numpy(float, copy=True)
    for task, cls in [("classification", CausiloClassifier), ("regression", CausiloRegressor)]:
        train, query, decode = {}, {}, {}
        for j, c in enumerate(x):
            rows = x[c].isna()
            y = x.loc[~rows, c]
            discrete = j in cats or y.nunique() <= 10
            if not rows.any() or discrete != (task == "classification"):
                continue
            if y.nunique() == 1:
                out[rows, j] = y.iloc[0]
                continue
            z = x.drop(columns=c)
            levels = None
            if discrete:
                codes, levels = pd.factorize(y, sort=True)
                y = pd.Series(codes, index=y.index)
            for i, (a, b) in enumerate(partitions(z.loc[~rows], z.loc[rows], y, discrete)):
                k = f"{j}_{i}"
                train[k] = (a, y)
                query[k] = b
                decode[k] = (j, levels)
        if not train:
            continue
        start = time.perf_counter()
        options = run.backend(task).model_options
        options["n_estimators"] = 2
        if task not in cache:
            cache[task] = cls(**options)
        model = cache[task]
        model.fit_batched(train)
        run.fit += time.perf_counter() - start
        outputs = (
            model.predict_proba_batched(query)
            if task == "classification"
            else model.predict_batched(query)
        )
        for k, values in outputs.items():
            j, levels = decode[k]
            if levels is not None:
                order = np.asarray(model.classes_batched_[k], dtype=int)
                labels = np.asarray(levels, float)[order]
                values = labels[values.argmax(axis=1)] if j in cats else values @ labels
            out[x.index.get_indexer(query[k].index), j] = values
    return out


if __name__ == "__main__":
    import signal

    from tabsil_train.benchmarks.unsupervised import impute as api

    cache = {}

    def stop(*args):
        raise SystemExit("condition deadline")

    signal.signal(signal.SIGALRM, stop)
    for name in api.TABLES:
        try:
            data, cats, _ = api.load(name)
            for seed in range(3):
                for rate in [10, 30, 50]:
                    signal.alarm(290)
                    truth, mask = api.make_split(name, data, rate / 100, seed)
                    x = pd.DataFrame(
                        np.where(mask, np.nan, truth), columns=[f"x{i}" for i in range(truth.shape[1])]
                    )
                    for j in cats:
                        x[f"x{j}"] = x[f"x{j}"].astype("category")

                    def score(run):
                        pred = reconstruct(run, x, cats, cache)
                        np.testing.assert_array_equal(pred[~mask], truth[~mask])
                        if not np.isfinite(pred).all():
                            raise ValueError("missing output")
                        s = api.score(truth, pred, mask, cats)
                        return {k: v if np.isfinite(v) else None for k, v in s.items() if k != "columns"}

                    measure(
                        dict(
                            dataset=name,
                            shift=f"openml{rate}",
                            seed=seed,
                            method="stratify",
                            mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                            table=hashlib.sha256(truth.tobytes()).hexdigest(),
                        ),
                        score,
                    )
                    signal.alarm(0)
        except Exception as exc:
            record(dataset=name, error=str(exc)[:200])
