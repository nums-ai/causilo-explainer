"""Bivariate simulation protocol for roadmap 08.

Independent unit: (mechanism, seed). Reuse structural parameters across n,
shifts, environments and splits. Reuse latent draws across shift variants
and nest the smaller n in the larger one. Each environment and split has
its own streams for cause and noise. Only scoring should call truth().
"""

from __future__ import annotations

import numpy as np

MECHANISMS = (
    "linear_gaussian",
    "linear_nongaussian",
    "quadratic",
    "cubic",
    "sine",
    "exponential",
    "mlp",
    "heteroscedastic",
    "multiplicative",
    "post_nonlinear",
)
B_MECHANISMS = ("linear_nongaussian", "quadratic", "sine", "mlp", "heteroscedastic")
SHIFTS = ("none", "mean", "variance", "distribution", "noise", "function", "both")
Split = tuple[np.ndarray, np.ndarray]


def truth(seed: int) -> int:
    """Return +1 for cause in column zero and -1 for cause in column one."""
    return 1 if seed % 2 == 0 else -1


def _draw(mechanism: str, seed: int, n: int, domain: int, split: int, shift: str) -> np.ndarray:
    if n < 1 or shift not in SHIFTS:
        raise ValueError("Expected positive n and a registered shift")
    key = (seed, MECHANISMS.index(mechanism))
    params = np.random.default_rng((*key, 0))
    cause = np.random.default_rng((*key, 1, domain, split))
    noise = np.random.default_rng((*key, 2, domain, split))
    x = cause.normal(size=n)
    if shift in ("mean", "both"):
        x += 1.25
    elif shift == "variance":
        x *= 1.8
    elif shift == "distribution":
        # Symmetric Gaussian mixture with population mean 0 and variance 1.
        x = np.sqrt(0.19) * x + 0.9 * np.random.default_rng((*key, 3, domain, split)).choice(
            [-1, 1], size=n
        )

    e = noise.normal(size=n)
    if mechanism == "linear_nongaussian":
        e = np.random.default_rng((*key, 4, domain, split)).laplace(scale=1 / np.sqrt(2), size=n)
    gain = params.choice([-1, 1]) * params.uniform(0.8, 1.2)
    scale = params.uniform(0.2, 0.45)
    signal = x
    if mechanism == "quadratic":
        signal = (x**2 - 1) / np.sqrt(2)
    elif mechanism == "cubic":
        signal = x**3 / np.sqrt(15)
    elif mechanism == "sine":
        signal = np.sqrt(2) * np.sin(params.uniform(1.5, 3) * x)
    elif mechanism == "exponential":
        signal = np.exp(0.7 * x) - np.exp(0.245)
    elif mechanism == "mlp":
        weights, bias, out = params.normal(size=(3, 16))
        signal = np.tanh(x[:, None] * weights + bias) @ out / 4
    elif mechanism == "heteroscedastic":
        scale = scale * (0.25 + np.abs(x))

    if shift in ("function", "both"):
        signal = signal + 1.5 * np.tanh(x)
    if shift == "noise":
        scale *= 2
    y = gain * signal + scale * e
    if mechanism == "multiplicative":
        y = gain * x * np.exp(scale * e)
    elif mechanism == "post_nonlinear":
        y = np.arcsinh(y)
    return np.column_stack((x, y) if truth(seed) == 1 else (y, x))


def sample(mechanism: str, seed: int, n: int) -> Split:
    """Return independent context and test arrays of shape (n, 2) each."""
    return _draw(mechanism, seed, n, 0, 0, "none"), _draw(mechanism, seed, n, 0, 1, "none")


def environments(mechanism: str, shift: str, seed: int, n: int) -> tuple[Split, Split]:
    """Return (context, test) in each of two environments, shifted only in the second."""
    if mechanism not in B_MECHANISMS:
        raise ValueError("Expected a registered B mechanism")
    return sample(mechanism, seed, n), (
        _draw(mechanism, seed, n, 1, 0, shift),
        _draw(mechanism, seed, n, 1, 1, shift),
    )


def _check(rows: tuple[np.ndarray, ...], n: int) -> None:
    table = np.vstack(rows)
    if table.shape != (len(rows) * n, 2) or not np.isfinite(table).all():
        raise ValueError("Bad SCM shape or nonfinite data")
    if np.unique(table, axis=0).shape[0] != len(table):
        raise ValueError("Repeated observations across context, test or environments")


def validate() -> dict[str, object]:
    """Check every pilot and main grid cell without loading a predictor."""
    counts = {"A": 0, "B": 0}
    for n in (128, 512):
        for seed in (*range(10), 100):
            for index, mechanism in enumerate(MECHANISMS):
                rows = sample(mechanism, seed, n)
                _check(rows, n)
                col = 0 if seed % 2 == 0 else 1
                for split, data in enumerate(rows):
                    # Reconstruct the parent independently of observed ordering.
                    x = np.random.default_rng((seed, index, 1, 0, split)).normal(size=n)
                    np.testing.assert_array_equal(data[:, col], x)
                counts["A"] += 1
                if mechanism not in B_MECHANISMS:
                    continue
                ref = environments(mechanism, "none", seed, n)[1]
                for shift in SHIFTS:
                    base, target = environments(mechanism, shift, seed, n)
                    _check((*base, *target), n)
                    np.testing.assert_array_equal(base, rows)
                    for data, original in zip(target, ref, strict=True):
                        x = original[:, col]
                        if shift in ("mean", "both"):
                            x = x + 1.25
                        elif shift == "variance":
                            x = x * 1.8
                        elif shift == "distribution":
                            np.testing.assert_allclose(abs(data[:, col] - np.sqrt(0.19) * x), 0.9)
                            continue
                        np.testing.assert_array_equal(data[:, col], x)
                        if np.array_equal(data[:, 1 - col], original[:, 1 - col]) != (shift == "none"):
                            raise ValueError("Unexpected target response to shift")
                    counts["B"] += 1
    return {"validated": counts, "unit": ["mechanism", "seed"], "seeds": [*range(10), 100]}
