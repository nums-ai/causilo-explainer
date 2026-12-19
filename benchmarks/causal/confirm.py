"""Independent n=128 holdout for the support-restricted M3 hypothesis."""

from itertools import product

import numpy as np

if __package__:
    from .scm import B_MECHANISMS, environments, truth
    from .track_b import _mss
else:
    from scm import B_MECHANISMS, environments, truth
    from track_b import _mss


def endpoints(env: tuple, predict) -> dict:
    """Compare M3 using unfiltered, directional and shared support masks."""
    a, b = (pair[0] for pair in env)
    lo = np.maximum(a.min(0), b.min(0))
    hi = np.minimum(a.max(0), b.max(0))
    scale = np.maximum(np.vstack([a, b]).var(0), 1e-12)
    differences = {name: [] for name in ("all", "directional", "shared")}
    sizes = []
    for t, (_, test) in enumerate(env):
        inside = (test >= lo) & (test <= hi)
        shared = inside.all(1)
        sizes.append([int(inside[:, 0].sum()), int(inside[:, 1].sum()), int(shared.sum())])
        for x, y in ((0, 1), (1, 0)):
            errors = []
            for context in (env[1 - t][0], env[t][0]):
                mu = predict(context[:, x], context[:, y], test[:, x])
                errors.append((test[:, y] - mu) ** 2 / scale[y])
            gap = errors[0] - errors[1]
            for name, mask in (
                ("all", np.ones(len(gap), bool)),
                ("directional", inside[:, x]),
                ("shared", shared),
            ):
                if mask.any():
                    differences[name].append((2 * x - 1) * float(gap[mask].mean()) / 2)
    return dict(sizes=sizes, scores={k: sum(v) if len(v) == 4 else None for k, v in differences.items()})


def run(predict, pilot: bool, budget=None, batch_size=1):
    """Confirm support effects and repeat on a fixed larger independent grid."""
    n = 128
    shifts = ("mean", "variance", "distribution")
    if pilot:
        shifts += ("none", "function")
    seeds = range(10, 30) if pilot else range(200, 300)
    for mechanism, shift, seed in product(B_MECHANISMS, shifts, seeds):
        env = environments(mechanism, shift, seed, n)
        meta = dict(
            mechanism=mechanism,
            shift=shift,
            n=n,
            seed=seed,
            control=shift == "none",
            assumption_violation=shift == "function",
        )
        result = endpoints(env, predict)
        for name, value in result["scores"].items():
            yield dict(
                **meta,
                method=f"M3-{name}",
                score=value if value is not None else 0.0,
                abstain=value is None or abs(value) <= 0.01,
                truth=truth(seed),
                sizes=result["sizes"],
                empty=value is None,
            )
        if not pilot:
            small = environments(mechanism, shift, seed, 64)
            half = endpoints(small, predict)
            value = half["scores"]["directional"]
            yield dict(
                **dict(meta, n=64),
                method="M3-half",
                score=value if value is not None else 0.0,
                abstain=value is None or abs(value) <= 0.01,
                truth=truth(seed),
                sizes=half["sizes"],
                empty=value is None,
            )
        yield from _mss(env, meta)
