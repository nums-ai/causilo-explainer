"""Bidirectional held-out residual tests. See track_a.md for the protocol."""

from collections.abc import Callable, Iterator
from statistics import NormalDist
from typing import Any

import numpy as np
from scm import MECHANISMS, sample, truth

_WIDTH = 2 * NormalDist().inv_cdf(0.95)


def _kernel(v: np.ndarray) -> np.ndarray:
    distances = np.square(np.subtract.outer(v, v))
    positive = distances[distances > 0]
    if not positive.size:
        return np.zeros_like(distances)
    k = np.exp(-distances / np.median(positive))
    center = k.mean(axis=0)
    return k - center - center[:, None] + center.mean()


def _test(x: np.ndarray, residual: np.ndarray, permutations: int, seed: int) -> tuple[float, float]:
    if x.ndim != 1 or residual.shape != x.shape or not np.isfinite([x, residual]).all():
        raise ValueError("Expected two finite vectors of equal length")
    k, gram = _kernel(x), _kernel(residual)
    stat = float(np.sum(k * gram))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        order = rng.permutation(len(x))
        exceed += int(np.sum(k * gram[np.ix_(order, order)]) >= stat)
    return stat / len(x), (1 + exceed) / (1 + permutations)


def _residual(y: np.ndarray, pred: np.ndarray, quantiles: bool) -> np.ndarray:
    if not quantiles:
        if pred.shape != y.shape:
            raise ValueError("Expected a conditional mean per query")
        return y - pred
    if pred.shape != (len(y), 3) or not np.isfinite(pred).all() or (np.diff(pred, axis=1) < 0).any():
        raise ValueError("Expected finite ordered 5%, 50%, 95% quantiles per query")
    lo, median, hi = pred.T
    return (y - median) / np.maximum((hi - lo) / _WIDTH, 1e-8)


def _pair(
    predict: Callable,
    train: np.ndarray,
    test: np.ndarray,
    quantiles: bool,
    seed: int,
    permutations: int,
    batch_size: int = 1,
) -> dict[str, Any]:
    stats, ps = [], []
    tables = [(train[:, i], train[:, 1 - i], test[:, i]) for i in (0, 1)]
    predictions = (
        predict.infer(tables, quantiles=quantiles, batch=True)
        if batch_size > 1
        else [predict(*table, quantiles=quantiles) for table in tables]
    )
    for i in (0, 1):
        q, target = test[:, i], test[:, 1 - i]
        pred = np.asarray(predictions[i], dtype=float)
        stat, p = _test(q, _residual(target, pred, quantiles), permutations, seed)
        stats.append(stat)
        ps.append(p)
    score = stats[1] - stats[0]
    chosen = int(score < 0)
    result = dict(score=score, hsic=stats)
    if permutations:
        result.update(p=ps, abstain=not (score and ps[chosen] > 0.05 >= ps[1 - chosen]))
    return result


def _estimate(
    predict: Callable, train: np.ndarray, test: np.ndarray, method: str, seed: int, batch_size: int = 1
) -> dict[str, Any]:
    if method != "M2":
        return _pair(predict, train, test, method == "M1", seed, 99, batch_size)
    rng = np.random.default_rng([seed, 2718])
    scores = [
        _pair(
            predict, train[rng.integers(len(train), size=len(train))], test, True, seed, 0, batch_size
        )["score"]
        for _ in range(5)
    ]
    score = float(np.median(scores))
    support = float(np.mean(np.sign(scores) == np.sign(score))) if score else 0.0
    return dict(score=score, stability=support, bootstrap_scores=scores, abstain=support < 0.8)


def run(
    predict: Callable, pilot: bool, budget: int | None = None, batch_size: int = 1
) -> Iterator[dict[str, Any]]:
    """Yield one diagnostic record per method, SCM and context size."""
    mechanisms = ("linear_gaussian", "quadratic", "heteroscedastic") if pilot else MECHANISMS
    for seed in (100,) if pilot else range(10):
        for n in (128,) if pilot else (128, 512):
            if budget and n != budget:
                continue
            for mechanism in mechanisms:
                train, test = sample(mechanism, seed, n)
                center = train.mean(axis=0)
                scale = np.maximum(train.std(axis=0), 1e-8)
                train, test = (train - center) / scale, (test - center) / scale
                for method in ("M0", "M1", "M2"):
                    result = _estimate(predict, train, test, method, seed, batch_size)
                    swapped = _estimate(
                        predict, train[:, ::-1].copy(), test[:, ::-1].copy(), method, seed, batch_size
                    )
                    yield dict(
                        method=method,
                        mechanism=mechanism,
                        seed=seed,
                        n=n,
                        truth=truth(seed),
                        control=mechanism == "linear_gaussian",
                        swap_score=swapped["score"],
                        swap_abstain=swapped["abstain"],
                        **result,
                    )
