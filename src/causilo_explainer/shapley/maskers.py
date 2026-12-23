"""Build and score fixed-context coalitions in bounded batches."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def score_masks(
    query: pd.DataFrame,
    score: Callable[[pd.DataFrame], np.ndarray],
    masks: list[int],
    background: pd.DataFrame | None,
    batch_size: int,
    outputs: int,
) -> tuple[dict[int, np.ndarray], int]:
    """Score each distinct mask once, averaging over whole donor rows."""
    donors = 1 if background is None else len(background)
    width = query.shape[1]
    totals = np.zeros((len(masks), outputs))
    # The full coalition has no replacements and needs only one prediction.
    if masks[-1] != (1 << width) - 1:
        raise ValueError("The full query must be the final coalition.")
    count = (len(masks) - 1) * donors + 1
    for start in range(0, count, batch_size):
        positions, donor_rows = np.divmod(np.arange(start, min(start + batch_size, count)), donors)
        batch = masked_rows(query, background, [masks[i] for i in positions], donor_rows)
        values = score(batch)
        np.add.at(totals, positions, values)
    totals[:-1] /= donors
    if not np.isfinite(totals).all():
        raise ValueError("Nonfinite coalition average.")
    return dict(zip(masks, totals)), count


def masked_rows(
    query: pd.DataFrame, background: pd.DataFrame | None, masks: list[int], donor_rows: np.ndarray
) -> pd.DataFrame:
    """Construct only the requested (coalition, donor) pairs."""
    width = query.shape[1]
    # Python integers keep feature sets wider than a machine word intact.
    packed = b"".join(mask.to_bytes((width + 7) // 8, "little") for mask in masks)
    bits = np.frombuffer(packed, dtype=np.uint8).reshape(len(masks), -1)
    keep = np.unpackbits(bits, axis=1, count=width, bitorder="little").astype(bool)
    batch = query.iloc[np.zeros(len(masks), dtype=int)].reset_index(drop=True)
    if background is None:
        return batch.where(keep)
    return batch.where(keep, background.iloc[donor_rows].reset_index(drop=True))
