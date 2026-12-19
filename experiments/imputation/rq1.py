import hashlib
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .common import measure, record
from .metrics import columnwise_nrmse


def observed(run, x, cats, mode="observed"):
    start = time.perf_counter()
    out = x.astype({c: float for j, c in enumerate(x) if j not in cats})
    for j, c in enumerate(x):
        rows = x[c].isna()
        if not rows.any():
            continue
        y = x.loc[~rows, c]
        if y.nunique() == 1:
            out.loc[rows, c] = y.iloc[0]
            continue
        z = x.drop(columns=c)
        task = "classification" if j in cats else "regression"
        if mode != "observed" and len(y) > 1024:
            order = z.loc[~rows].isna().sum(axis=1).sort_values(kind="stable").index
            chosen = order[:1024]
            if j in cats:
                chosen = chosen.union(y.drop_duplicates().index, sort=False)
            y = y.loc[chosen]

        def predict(seed):
            model = run.backend(task, seed).prepare(z.loc[y.index], y)
            return model(z.loc[rows]).to_numpy()

        values = predict(42)
        if mode == "refine":
            second = predict(43)
            unstable = values != second if j in cats else np.abs(values - second) > 0.1 * y.std()
            if unstable.any():
                third = predict(44)
                if j in cats:
                    values = np.where(second == third, second, values)
                else:
                    values = np.where(unstable, (values + second + third) / 3, values)
        out.loc[rows, c] = values
    run.fit = time.perf_counter() - start
    return out


def bench(name, truth, mask, cats, pattern, seed, methods, ts=None):
    x = pd.DataFrame(np.where(mask, np.nan, truth), columns=[f"x{i}" for i in range(truth.shape[1])])
    for j in cats:
        x[f"x{j}"] = x[f"x{j}"].astype("category")

    def score(run):
        if method in ("observed", "context", "refine"):
            pred = observed(run, x, cats, method).to_numpy(float)
        elif method in ("missforest", "mice", "tabsil"):
            fn = {"missforest": api.impute_missforest, "mice": api.impute_mice, "tabsil": ts}[method]
            pred = fn(x.to_numpy(float), cats, seed)
            if isinstance(pred, dict):
                pred = pred["tabsil"]
        else:
            pred = run.complete(x, None, method)[0].to_numpy(float)
        np.testing.assert_array_equal(pred[~mask], truth[~mask])
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite")
        if pattern.startswith("openml"):
            s = api.score(truth, pred, mask, cats)
            return {k: v if np.isfinite(v) else None for k, v in s.items() if k != "columns"}
        return columnwise_nrmse(truth, pred, mask)

    for method in methods:
        measure(
            dict(
                dataset=name,
                shift=pattern,
                seed=seed,
                method=method,
                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                table=hashlib.sha256(truth.tobytes()).hexdigest(),
            ),
            score,
        )


def main():
    global api
    from missbench.datasets import OPENML_DATASETS, fetch_openml_dataset
    from missbench.patterns import PATTERNS, induce_missingness, pattern_seed
    from tabsil_train.benchmarks.unsupervised import impute as api

    remaining = "--remaining" in sys.argv
    numeric_only = "--numeric-pilot" in sys.argv or remaining
    methods = ["median", "pr12", "observed"] + (["reuse"] if numeric_only else [])
    tables = {}
    pilot_keys = ("mcar", "col_mar", "self_mnar", "block_mnar")
    pilot_names = list(OPENML_DATASETS)[:8]
    for name in OPENML_DATASETS if remaining else pilot_names:
        try:
            data = fetch_openml_dataset(name, OPENML_DATASETS[name]).to_numpy()
            for key in PATTERNS if remaining else pilot_keys:
                if remaining and name in pilot_names and key in pilot_keys:
                    continue
                p = PATTERNS[key]
                missing, truth = induce_missingness(data, p, 0.4, pattern_seed(name, p, 0.4, 0))
                tables[name, key] = (truth, np.isnan(missing))
                if not remaining:
                    bench(name, truth, np.isnan(missing), [], key, 0, methods)
        except Exception as e:
            traceback.print_exc()
            record(dataset=name, error=str(e)[:200])
    splits = []
    for name in [] if numeric_only else api.TABLES:
        try:
            data, cats, _ = api.load(name)
            for seed in range(3):
                for rate in (10, 30, 50):
                    truth, mask = api.make_split(name, data, rate / 100, seed)
                    args = (name, truth, mask, cats, "openml" + str(rate), seed)
                    splits.append(args)
                    bench(*args, methods)
        except Exception as e:
            traceback.print_exc()
            record(dataset=name, error=str(e)[:200])
    try:
        from tabsil import from_pretrained

        ts = api.tabsil_imputer(*from_pretrained("aiden-jeon/tabsil-1-5", revision="v1.5"), 8, "cuda")
    except Exception as e:
        record(dataset="tabsil", error=str(e)[:200])
        ts = None
    extra = ["missforest", "mice"] + (["tabsil"] if ts else [])
    for args in splits:
        bench(*args, extra, ts)
    for (name, key), (truth, mask) in tables.items():
        bench(name, truth, mask, [], key, 0, extra, ts)


if __name__ == "__main__":
    main()
