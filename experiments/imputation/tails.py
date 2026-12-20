"""Robust target scaling with posterior integration in the original units."""

import numpy as np


def parameters(values):
    a, center, b = np.quantile(values, [0.25, 0.5, 0.75])
    scale = max((b - a) / 1.349, np.std(values) * 0.1)
    return center, scale, np.max(np.abs(values - center)) > 4 * scale


def integrate(q, levels):
    center, scale, heavy = parameters(levels)
    lower, upper = np.arcsinh((np.array([levels.min(), levels.max()]) - center) / scale)
    samples = center + scale * np.sinh(np.clip(q, lower, upper))
    return samples.mean(axis=1), np.quantile(samples, 0.5, axis=1), heavy
