"""Paired permutations with equal representation of every reference row."""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np

from .._prediction import PredictionTarget
from .feature import FeatureShapley, check_replay
from .maskers import masked_rows

Quality = Literal["fast", "balanced", "high"]

# Maximum paths at 16 donors, absolute probability SE and relative regression SE.
_PRESETS = {"fast": (128, 0.01, 0.05), "balanced": (256, 0.005, 0.02), "high": (512, 0.002, 0.01)}


@dataclass(frozen=True)
class Plan:
    estimator: str
    rows: int
    calls: int
    rounds: int = 0
    tolerance: float = 0.0


def plan(width: int, settings: FeatureShapley, quality: Quality | None, probability: bool) -> Plan:
    """Bound model work before generating permutations or constructing inputs."""
    donors = len(settings.background) if settings.background is not None else 1
    batch = settings.batch_size
    if quality is not None:
        if not isinstance(quality, str) or quality not in _PRESETS:
            raise ValueError("Choose quality='fast', 'balanced' or 'high'.")
        paths, absolute, relative = _PRESETS[quality]
        rounds = max(4, ceil(paths / (2 * donors)))
        rows = (1 + 2 * rounds * (width - 1)) * donors + 1
        if width <= 10 and (2**width - 1) * donors + 1 <= rows:
            rows = (2**width - 1) * donors + 1
            return Plan("exact", rows, ceil(rows / batch))
        # Checkpoints after 4, 8, 16 ... rounds can each require a partial batch.
        extra = (ceil(rounds / 4) - 1).bit_length()
        return Plan(
            "paired", rows, ceil(rows / batch) + extra, rounds, absolute if probability else relative
        )
    if settings.estimator == "exact":
        if width > 10:
            raise ValueError("Exact Shapley supports at most 10 features. Use permutation.")
        masks = 2**width - 1
    else:
        masks = min(2**width - 1, 1 + settings.n_permutations * (width - 1))
    rows = masks * donors + 1
    return Plan(settings.estimator, rows, ceil(rows / batch))


@dataclass(frozen=True)
class Estimate:
    values: np.ndarray
    errors: np.ndarray
    baseline: float
    paths: int
    evaluations: int
    stopped_early: bool


def _stable(blocks: np.ndarray, errors: np.ndarray, tolerance: float, probability: bool) -> bool:
    """Require agreement across independent halves as well as small standard errors."""
    effects = np.abs(blocks.mean(axis=0))
    limit = tolerance if probability else tolerance * effects.max()
    if errors.max() > limit:
        return False
    split = len(blocks) // 2

    def leading(half):
        impact = np.abs(half.mean(axis=0))
        return {i for i in np.argsort(-impact, kind="stable")[:3] if impact[i] > limit}

    return leading(blocks[:split]) == leading(blocks[split:])


def paired(target: PredictionTarget, settings: FeatureShapley, work: Plan) -> Estimate:
    """Average each order and its reverse, then average a full round across donors."""
    query = target.query
    width = query.shape[1]
    full = (1 << width) - 1
    background = settings.background
    if background is not None:
        background = background.reindex(columns=query.columns)
    donors = len(background) if background is not None else 1
    rng = np.random.default_rng(settings.random_state)
    cache: dict[tuple[int, int], float] = {}
    samples: list[np.ndarray] = []
    end = 4
    retry = 0
    while True:
        # Every independent round contains one pair per donor. Do not treat
        # the two dependent orders within a pair as independent SE samples.
        paths = []
        missing = set()
        for _ in range(len(samples), end):
            pairs = []
            for donor in range(donors):
                order = rng.permutation(width)
                mask = 0
                before = []
                for feature in order:
                    before.append(mask)
                    mask |= 1 << int(feature)
                for subset in before:
                    for bits in (subset, full ^ subset):
                        key = (bits, 0 if bits == full else donor)
                        if key not in cache:
                            missing.add(key)
                pairs.append((order, before))
            paths.append(pairs)
        keys = sorted(missing)
        for start in range(0, len(keys), settings.batch_size):
            chunk = keys[start : start + settings.batch_size]
            rows = masked_rows(query, background, [m for m, _ in chunk], np.array([d for _, d in chunk]))
            cache.update(zip(chunk, target.scores(rows)))
        if not samples:
            retry = check_replay(
                target.run,
                np.asarray(cache[full, 0]),
                np.asarray(target.prediction),
                target.scores,
                target.run.queries,
                target.position,
            )
            cache[full, 0] = target.prediction
        for pairs in paths:
            values = np.zeros(width)
            for donor, (order, before) in enumerate(pairs):
                low, high = cache[0, donor], target.prediction
                for feature, mask in zip(order, before):
                    after = mask | (1 << int(feature))
                    forward = target.prediction if after == full else cache[after, donor]
                    reverse = cache[full ^ after, donor]
                    values[feature] += (forward - low) + (high - reverse)
                    low, high = forward, reverse
            samples.append(values / (2 * donors))
        blocks = np.stack(samples)
        errors = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
        if end == work.rounds or _stable(
            blocks, errors, work.tolerance, target.run.probabilities is not None
        ):
            break
        end = min(2 * end, work.rounds)
    baseline = float(np.mean([cache[0, d] for d in range(donors)]))
    return Estimate(
        blocks.mean(axis=0), errors, baseline, 2 * end * donors, len(cache) + retry, end < work.rounds
    )
