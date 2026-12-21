import numpy as np
import pandas as pd
import pytest

from .fixed_report import KEYS
from .panel_report import paired_times
from .panel_warm import conditions


def test_masks_cover_each_shift_once():
    shifts = [s for i in range(4) for s in conditions(i)]
    assert len(shifts) == len(set(shifts)) == 8
    assert ("original", "original") not in shifts


def test_timing_requires_exact_replay():
    keys = pd.MultiIndex.from_product(
        [range(34), range(8), [0], ["hash"], ["split"], ["gpu"]], names=KEYS
    )
    reference = pd.DataFrame({"native": 1.0, "peer": 0.95}, index=keys)
    frames = []
    for method, loss in [("native", 1.0), ("policy", 0.95)]:
        df = keys.to_frame(index=False).assign(method=method, loss=loss)
        df["warm_seconds"] = [[0.25] * 20 for _ in range(len(df))]
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    assert paired_times(rows, reference).shape == (2, 272, 20)
    for field, value in [
        ("mask", "other"),
        ("device", "cpu"),
        ("warm_seconds", [0.1] * 19),
        ("warm_seconds", [np.nan] * 20),
    ]:
        changed = rows.copy()
        changed.at[0, field] = value
        with pytest.raises(ValueError):
            paired_times(changed, reference)
    rows.at[0, "loss"] = 0.8
    with pytest.raises(AssertionError):
        paired_times(rows, reference)
