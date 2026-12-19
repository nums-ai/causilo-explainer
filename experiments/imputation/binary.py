"""Fast path for dense binary categorical tables with string levels 0 and 1."""

import time

import numpy as np
import pandas as pd


def encode(context, query):
    # Sorted ordinal encoding on a context containing only 0/1 strings.
    # Unknown levels in a constant training column must map to NaN.
    lo = np.min(np.where(np.isnan(context), 2, context), axis=0)
    hi = np.max(np.where(np.isnan(context), -1, context), axis=0)
    single = lo >= hi
    context[:, single] = np.where(np.isnan(context[:, single]), np.nan, 0)
    query[:, single] = np.where(query[:, single] == lo[single], 0, np.nan)
    return context, query


def complete(run, x, q, method, seed=42, *, limit=None):
    from causilo import CausiloClassifier

    start = time.perf_counter()
    if method not in ("observed", "reuse", "draw") or not x.columns.equals(q.columns):
        raise ValueError("Expected matched binary tasks")
    if any(not z.isin(["0", "1"]).where(z.notna(), True).all().all() for z in (x, q)):
        raise ValueError("Expected binary string levels")
    a = x.to_numpy(dtype=float, na_value=np.nan, copy=True)
    b = q.to_numpy(dtype=float, na_value=np.nan, copy=True)
    ma, mb = np.isnan(a), np.isnan(b)
    n = (~ma).sum(axis=0)
    if not n.min():
        raise ValueError("No training observations")
    ones = np.nansum(a, axis=0)
    defaults = np.where(
        ones * 2 == n, a[(~ma).argmax(axis=0), np.arange(len(n))], (ones * 2 > n).astype(float)
    )
    nonconstant = (ones > 0) & (ones < n)
    chain = method != "observed"
    if chain:
        a = np.where(ma, defaults, a)
        b = np.where(mb, defaults, b)
    query_source = b if chain else b.copy()
    rng = np.random.default_rng(seed)
    test_rng = np.random.default_rng(seed)
    if method == "draw":
        test_rng.random(int(ma[:, nonconstant].sum()))
    states = run.training_states if method == "draw" else None
    saved = None
    if states is not None and seed in states:
        before, saved = states[seed]
        if not x.equals(before):
            raise ValueError("Training state mismatch")
        run.training_hits += 1
    run.fit += time.perf_counter() - start
    for j in range(len(n) if limit is None else limit):
        train = ma[:, j] & chain
        test = mb[:, j]
        if saved is not None:
            a[train, j] = saved[train, j]
            train = np.zeros_like(train)
        if not (train.any() or test.any()):
            continue
        if not nonconstant[j]:
            a[train, j] = defaults[j]
            b[test, j] = defaults[j]
            continue
        start = time.perf_counter()
        cols = np.arange(len(n)) != j
        observed = ~ma[:, j]
        context = a[np.ix_(observed, cols)]
        query = np.concatenate((a[np.ix_(train, cols)], query_source[np.ix_(test, cols)]))
        context, query = encode(context, query)
        opts = run.backend("classification", seed).model_options
        key = ("binary", tuple(sorted(opts.items())))
        if key not in run.cache:
            run.cache[key] = CausiloClassifier(**opts)
        model = run.cache[key]
        model.fit(context, a[observed, j].astype(int))
        run.fit += time.perf_counter() - start
        for out, rows, data, stream in [
            (a, train, query[: train.sum()], rng),
            (b, test, query[train.sum() :], test_rng),
        ]:
            if not len(data):
                continue
            if method == "draw":
                prob = model.predict_proba(data)
                values = (prob[:, 0] < stream.random(len(data))).astype(float)
            else:
                values = model.predict(data)
            out[rows, j] = values

    if states is not None and saved is None and limit is None:
        states[seed] = x.copy(), a.copy()

    def restore(frame, values, missing):
        if limit is None and not np.isfinite(values).all():
            raise ValueError("Incomplete binary reconstruction")
        result = pd.DataFrame(
            np.where(values == 1, "1", "0"), columns=frame.columns, index=frame.index, dtype=object
        )
        np.testing.assert_array_equal(result.to_numpy()[~missing], frame.to_numpy()[~missing])
        return result

    return (restore(x, a, ma) if chain else x), restore(q, b, mb)
