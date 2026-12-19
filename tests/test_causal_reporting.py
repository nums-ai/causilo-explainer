"""Contracts for external protocols and clustered score summaries."""

import numpy as np
import pytest

from benchmarks.causal.external import dependence, score, weighted
from benchmarks.causal.report import metrics, paired


def test_blocked_hsic():
    x, z = np.random.default_rng(22).normal(size=(2, 270))

    def kernel(v):
        d = np.square(np.subtract.outer(v, v))
        bw = d[:100, :100]
        k = np.exp(-d / np.median(bw[bw > 0]))
        return k - k.mean(0) - k.mean(1)[:, None] + k.mean()

    assert dependence(x, z) == pytest.approx(np.sum(kernel(x) * kernel(z)) / len(x))

    def predict(x, y, q, quantiles):
        assert quantiles
        np.testing.assert_array_equal(x, q)
        return np.tile(np.quantile(y, [0.05, 0.5, 0.95]), (len(q), 1))

    table = np.column_stack([x, z])
    assert score(table, predict) == pytest.approx(-score(table[:, ::-1], predict))


def test_weighted_and_selective():
    rows = [
        dict(score=2, weight=0.25, truth=1, abstain=False),
        dict(score=-1, weight=0.75, truth=1, abstain=True),
    ]
    assert weighted(rows) == dict(accuracy=0.25, audrc=0.625, pairs=2)
    assert metrics(rows)["risk"] == 0
    assert metrics(rows)["accuracy"] == 0.5
    assert metrics(rows)["audrc"] == 0.75
    assert metrics(rows)["accuracy_half"] == 1


def test_clustered_pairing():
    rows = [
        dict(method=m, score=s, mechanism="sine", seed=i, shift=shift, truth=1)
        for m, s in [("a", 1), ("b", -1)]
        for i in range(10)
        for shift in ("mean", "variance")
    ]
    assert paired(rows, "a", "b") == dict(units=10, paired_cases=20, delta=1, ci95=[1, 1])


def test_constant_prefix_bandwidth():
    fallback = []
    x = np.r_[np.zeros(110), np.arange(50)]
    assert dependence(x, x, fallback) > 0
    assert fallback == [0, 1]


@pytest.mark.parametrize("binary", ["47", "70", "107"])
def test_reject_equal_count_tuebingen_substitution(binary):
    from benchmarks.causal.audit import check_tuebingen

    univariate = {str(i) for i in range(1, 109)} - {"52", "53", "54", "55", "71", "105"}
    expected = univariate - {"47", "70", "107"}
    assert check_tuebingen(univariate, expected) == expected
    for eligible in expected:
        swapped = (expected - {eligible}) | {binary}
        assert len(swapped) == 99
        with pytest.raises(ValueError, match="Unexpected Tuebingen IDs"):
            check_tuebingen(univariate, swapped)


def test_subset_does_not_use_truth_or_order():
    from benchmarks.causal.external import subset

    rows = [("a", str(i), None, 1, 1.0) for i in range(30)]
    ids = [row[1] for row in subset(rows)]
    assert len(set(ids)) == 10
    assert ids == [row[1] for row in subset([(r[0], r[1], None, -1, 1.0) for r in reversed(rows)])]


def test_timing_rejects_mismatched_input_and_member_counts(tmp_path):
    import json

    from benchmarks.causal.external import subset
    from benchmarks.causal.timing import summary

    manifest = [
        dict(group=str(g), pid=str(i), truth=1, n=10, weight=1) for g in range(19) for i in range(10)
    ]
    (tmp_path / "pairs.jsonl").write_text("\n".join(map(json.dumps, manifest)))
    index = {(r["group"], r["pid"]): r for r in manifest}
    results = [
        dict(
            index[k],
            causilo=dict(score=1, seconds=1, members=1),
            reference=dict(score=1, seconds=3, members=1),
        )
        for k in subset(index)
    ]

    def check():
        (tmp_path / "timing.jsonl").write_text("\n".join(map(json.dumps, results)))
        return summary(tmp_path, tmp_path, True)

    assert check()["speedup"] == 3
    results[0]["causilo"]["members"] = 2
    with pytest.raises(ValueError, match="counts"):
        check()
    results[0]["weight"] = 0.5
    with pytest.raises(ValueError, match="weight"):
        check()
