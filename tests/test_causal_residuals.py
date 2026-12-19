"""Offline contract checks for the held-out bivariate research protocol."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def track(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks" / "causal"))
    import track_a

    return track_a


def test_kernel_and_quantiles(track):
    x = np.arange(20.0)
    assert track._test(x, x, 99, 1)[1] == 0.01
    assert track._test(x, np.ones_like(x), 99, 1) == (0.0, 1.0)
    q = np.column_stack([x - 1, x, x + 1])
    assert np.allclose(track._residual(x + 2, q, True), 3.2897072539)
    with pytest.raises(ValueError):
        track._residual(x, q[:, ::-1], True)


def test_swapped_pilot(track):
    def predict(x, y, q, quantiles):
        assert len(x) == len(y) == len(q) == 128
        assert not np.shares_memory(x, q)
        levels = np.array([0.05, 0.5, 0.95])
        return np.tile(np.quantile(y, levels), (len(q), 1)) if quantiles else np.full_like(q, y.mean())

    records = list(track.run(predict, True))
    assert len(records) == 9
    assert sum(r["control"] for r in records) == 3
    for row in records:
        assert row["score"] == pytest.approx(-row["swap_score"])
        assert row["abstain"] == row["swap_abstain"]
        if row["method"] == "M2":
            assert len(row["bootstrap_scores"]) == 5
