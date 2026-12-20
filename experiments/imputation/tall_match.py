"""Compare full-context thinning with an equal-cost second native member."""

import time

import numpy as np

from .batch_policy import resample
from .specialist import predict


def thin(x, missing):
    if not x.columns.equals(missing.columns):
        raise ValueError("Mismatched predictors")
    if max(len(x), len(missing)) > 40000 or x.shape[1] > 64:
        raise ValueError("Outside long-table budget")
    # Leave one third of the context intact. The rest receives only the
    # extra gaps needed to approximate the query marginal mask rates.
    selected = np.random.default_rng(89).permutation(len(x)) % 3 != 0
    changed = resample(x.iloc[selected], missing.to_numpy(), 97, True)
    mask = np.zeros(x.shape, dtype=bool)
    mask[selected] = changed.isna().to_numpy()
    return x.mask(mask)


def forecast(run, x, q, y, metric):
    def model(train, seed):
        return predict(run, train, q, y, metric, adapt=False, seed=seed)[0]

    base = model(x, 42)
    start = time.perf_counter()
    control = model(x, 137)
    original_time = time.perf_counter() - start
    start = time.perf_counter()
    altered = thin(x, q.isna())
    rate = float(altered.isna().to_numpy().mean() - x.isna().to_numpy().mean())
    peer = model(altered, 137) if rate else control
    return {
        "base": base,
        "dual": (base + control) / 2,
        "equal": (base + peer) / 2,
        "strong": 0.25 * base + 0.75 * peer,
        "peer": peer,
    }, dict(added=rate, control_seconds=original_time, extra_seconds=time.perf_counter() - start)
