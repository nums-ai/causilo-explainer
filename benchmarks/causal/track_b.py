"""Paired two-environment context replacement and sparse-shift baselines."""

import math
import time
from collections.abc import Callable, Iterator
from itertools import product

import numpy as np

if __package__:
    from .scm import B_MECHANISMS, SHIFTS, environments, truth
else:
    from scm import B_MECHANISMS, SHIFTS, environments, truth

GRID = (0, 4, 8, 16, 32, 64, 128, 256, 512)


def _summarize(k, losses):
    if losses is None:
        return None
    gap = np.asarray(losses) - losses[-1]
    area = float(np.dot(np.diff(k), (gap[:-1] + gap[1:]) / 2) / k[-1])
    recovery = next(int(m) for i, m in enumerate(k) if max(gap[i:]) <= 0.1 * max(gap[0], 0))
    return dict(loss=losses, area=area, gap=float(gap[0]), recovery=recovery)


def _curves(env, predict, batch_size=1):
    a, b = (e[0] for e in env)
    n = len(a)
    k = [m for m in GRID if m <= n]
    if k[-1] != n:
        raise ValueError("unsupported budget")
    lo = np.maximum(a.min(0), b.min(0))
    hi = np.minimum(a.max(0), b.max(0))
    scale = np.maximum(np.var(np.vstack([a, b]), axis=0), 1e-12)
    curves = []
    for e, (target, test) in enumerate(env):
        source = env[1 - e][0]
        for x, y in ((0, 1), (1, 0)):
            common = (test[:, x] >= lo[x]) & (test[:, x] <= hi[x])
            strata = dict(all=np.ones(n, bool), common=common, outside=~common)
            errors = []
            tables = []
            for m in k:
                ctx = np.concatenate((target[:m], source[m:]))
                tables.append((ctx[:, x], ctx[:, y], test[:, x]))
            predictions = []
            for i in range(0, len(k), batch_size):
                chunk = tables[i : i + batch_size]
                if len(chunk) == 1:
                    predictions.append(predict(*chunk[0]))
                else:
                    predictions.extend(predict.infer(chunk, quantiles=False, batch=True))
            if len(predictions) != len(k):
                raise ValueError("Incomplete batch")
            for value in predictions:
                pred = np.asarray(value)
                if pred.shape != (n,) or not np.isfinite(pred).all():
                    raise ValueError("invalid mean prediction")
                errors.append(np.square(test[:, y] - pred) / scale[y])
            curves.append(
                dict(
                    environment=e,
                    input=x,
                    k=k,
                    common_n=int(common.sum()),
                    **{
                        s: _summarize(
                            k,
                            np.mean(np.array(errors)[:, mask], axis=1).tolist() if mask.any() else None,
                        )
                        for s, mask in strata.items()
                    },
                )
            )
    return curves


def _scores(curves, key):
    def delta(s):
        if any(c[s] is None for c in curves):
            return None
        return sum((2 * c["input"] - 1) * c[s][key] for c in curves) / 2

    return {s: delta(s) for s in ("all", "common", "outside")}


def _fisher(x, y, z=None):
    v = np.column_stack((x, y) if z is None else (x, y, z))
    precision = np.linalg.pinv(np.corrcoef(v.T))
    r = -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])
    return math.erfc(math.atanh(min(abs(r), 1 - 1e-12)) * math.sqrt((len(x) - v.shape[1] - 1) / 2))


def _kci(x, y, z=None):
    from causallearn.utils.KCI.KCI import KCI_CInd, KCI_UInd

    if z is None:
        return float(KCI_UInd().compute_pvalue(x, y)[0])
    return float(KCI_CInd().compute_pvalue(x, y, z)[0])


def _baseline(env, test):
    pooled = [np.vstack(pair) for pair in env]
    x, y = (col[:, None] for col in np.vstack(pooled).T)
    label = np.repeat([0.0, 1.0], len(pooled[0]))[:, None]
    p = np.array([[test(x, label), test(y, label, x)], [test(y, label), test(x, label, y)]])
    if not np.isfinite(p).all():
        raise ValueError("invalid shift p-value")
    return p


def run(
    predict: Callable, pilot: bool, budget: int | None = None, batch_size: int = 1
) -> Iterator[dict]:
    """Yield one row per method and matched pair of environments."""
    grid = (
        (("sine", "heteroscedastic"), ("none", "mean", "function"), (128,), (100,))
        if pilot
        else (B_MECHANISMS, SHIFTS, (128, 512), range(10))
    )
    for mechanism, shift, n, seed in product(*grid):
        if budget and n != budget:
            continue
        env = environments(mechanism, shift, seed, n)
        meta = dict(
            mechanism=mechanism,
            shift=shift,
            n=n,
            seed=seed,
            control=shift == "none",
            assumption_violation=shift in ("noise", "function", "both"),
        )
        start = time.perf_counter()
        curves = _curves(env, predict, batch_size)
        elapsed = time.perf_counter() - start
        for method, key in [("M3", "gap"), ("M4", "area")]:
            scores = _scores(curves, key)
            score = scores["all"]
            yield dict(
                **meta,
                method=method,
                score=score,
                abstain=abs(score) <= 0.01,
                strata=scores,
                truth=truth(seed),
                shared_curve_seconds=elapsed,
                **(
                    dict(curves=curves, recovery_delta=_scores(curves, "recovery"))
                    if method == "M4"
                    else {}
                ),
            )
        if pilot:
            yield from _mss(env, meta)


def _mss(env, meta):
    seed = meta["seed"]
    for name, test in [("FisherZ", _fisher), ("KCI", _kci)]:
        start = time.perf_counter()
        try:
            p = _baseline(env, test)
        except (ImportError, ValueError, np.linalg.LinAlgError) as exc:
            for mode in ("hard", "soft"):
                yield dict(
                    **meta,
                    method=f"MSS-{name}-{mode}",
                    score=0.0,
                    abstain=True,
                    truth=truth(seed),
                    error=str(exc),
                )
            continue
        elapsed = time.perf_counter() - start
        for mode, penalty in [("hard", p < 0.025), ("soft", 1 - p)]:
            score = float(penalty[1].sum() - penalty[0].sum())
            yield dict(
                **meta,
                method=f"MSS-{name}-{mode}",
                score=score,
                truth=truth(seed),
                abstain=abs(score) <= 1e-12,
                pvalues=p.tolist(),
                shared_test_seconds=elapsed,
            )


def _cpu_case(case):
    mechanism, shift, n, seed = case
    meta = dict(
        mechanism=mechanism,
        shift=shift,
        n=n,
        seed=seed,
        control=shift == "none",
        assumption_violation=shift in ("noise", "function", "both"),
    )
    return list(_mss(environments(mechanism, shift, seed, n), meta))


def baselines(budget: int) -> Iterator[dict]:
    """Evaluate paired full-grid MSS methods separately on Studio CPU."""
    from concurrent.futures import ProcessPoolExecutor

    cases = product(B_MECHANISMS, SHIFTS, (budget,), range(10))
    with ProcessPoolExecutor(max_workers=4) as workers:
        for results in workers.map(_cpu_case, cases):
            yield from results
