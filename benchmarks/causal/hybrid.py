"""Frozen two-fold environment information and directional adaptation."""

from itertools import product

import numpy as np

if __package__:
    from .confirm import endpoints
    from .scm import B_MECHANISMS, environments, truth
    from .track_b import _mss
else:
    from confirm import endpoints
    from scm import B_MECHANISMS, environments, truth
    from track_b import _mss


def environment_gain(env: tuple, column: int) -> float:
    """OOF log score gain over a balanced environment prior for one column."""
    gains = []
    for fit in (0, 1):
        xs = [e[fit][:, column] for e in env]
        edges = np.quantile(np.concatenate(xs), np.arange(1, 8) / 8)
        counts = 1 + np.array([np.bincount(np.searchsorted(edges, x), minlength=8) for x in xs])
        for k, e in enumerate(env):
            bins = np.searchsorted(edges, e[1 - fit][:, column])
            gains.append(np.log(2 * counts[k, bins] / counts[:, bins].sum(0)).mean())
    return float(np.mean(gains))


def run(predict, pilot: bool, budget=None, batch_size=1):
    """Keep the three cause shifts separate from no-shift and mechanism diagnostics."""
    for mechanism, shift in product(
        B_MECHANISMS, ("mean", "variance", "distribution", "none", "function")
    ):
        diagnostic = shift in ("none", "function")
        for seed in range(300, 320 if diagnostic else 400):
            env = environments(mechanism, shift, seed, 128)
            result = endpoints(env, predict)
            gap = result["scores"]["directional"]
            gains = [environment_gain(env, j) for j in (0, 1)]
            info = gains[0] - gains[1]
            scores = {
                "M3-directional": gap,
                "G8": info,
                "M3-G8": gap + info if gap is not None else None,
            }
            meta = dict(
                mechanism=mechanism,
                shift=shift,
                n=128,
                seed=seed,
                control=shift == "none",
                assumption_violation=shift == "function",
            )
            for name, value in scores.items():
                yield dict(
                    **meta,
                    method=name,
                    score=value if value is not None else 0.0,
                    abstain=value is None or abs(value) <= 0.01,
                    truth=truth(seed),
                    sizes=result["sizes"],
                    gains=gains,
                    empty=value is None,
                )
            yield from _mss(env, meta)
