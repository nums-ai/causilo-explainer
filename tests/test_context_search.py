"""Look for planted effects outside the first rows and compare with full replay."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from causilo_explainer.analysis import analyze

from ._fixtures import ContextMean, Fit


def planted(n=128):
    X = pd.DataFrame({"value": np.arange(n)})
    y = pd.Series(np.zeros(n))
    y.iat[-3] = 128.0
    return Fit(ContextMean()).fit(X, y).run(X.iloc[:2])


def test_screening_keeps_individual_effects_within_budget():
    run = planted()
    refits = []

    def refit(features, labels):
        refits.append(tuple(labels.index))
        return run.refit(features, labels)

    batch = analyze(replace(run, refit=refit))
    row = batch.row(1)
    options = dict(top_k=3, max_evaluations=24, random_state=8)
    bound = row.estimate_cost("context_sensitivity", **options)
    assert bound["subset_fits"] == 24 and bound["rows_scored"] == 48
    assert not refits
    result = row.context_sensitivity(**options)
    assert result.n_groups > 0 and not result.search_complete
    assert result.n_rows_checked + result.n_groups == len(refits) == 24
    assert result.n_context_rows == 128
    assert all(set(range(128)) - {p} in [set(kept) for kept in refits] for p in result.changes.index)
    assert result.changes.index[0] == 125
    assert result.changes.iloc[0] == -1
    assert result.to_dict()["random_state"] == 8
    assert row.dashboard()._data["contextCoverage"]["checked"] == result.n_rows_checked
    result.removals.iloc[0, 2] = -100
    other = batch.row(1)
    assert other.estimate_cost("context_sensitivity", **options)["subset_fits"] == 0
    assert other.context_sensitivity(**options).changes.iloc[0] == -1
    assert other.context_sensitivity([125]).changes.iloc[0] == -1
    assert len(refits) == 24
    exhaustive = other.context_sensitivity(top_k=1, max_evaluations=128)
    assert exhaustive.search_complete and exhaustive.n_groups == 0
    assert exhaustive.changes.index.tolist() == [125]
    assert len(refits) == 128 + result.n_groups


def test_invalid_removals_and_failed_screening_remain_visible():
    run = planted(80)

    def refit(features, labels):
        if len(labels) < 79 or 77 not in labels.index:
            raise ValueError("unsupported subset")
        return run.refit(features, labels)

    row = analyze(replace(run, refit=refit)).row(0)
    subset = row.context_sensitivity(top_k=5, max_evaluations=19)
    assert subset.n_invalid_groups == subset.n_groups > 0
    assert not subset.search_complete
    full = row.context_sensitivity(top_k=80)
    assert full.n_invalid_rows == 1
    assert full.removals.error.iat[-1] == "unsupported subset"
    assert full.to_dict()["removals"]["data"][-1][1] is None


def test_moderate_context_spends_the_budget_on_single_rows_in_seeded_order():
    run = planted(64)
    first = analyze(run).row(0).context_sensitivity(top_k=16, max_evaluations=16)
    assert (first.n_rows_checked, first.n_groups) == (16, 0)
    assert not first.search_complete
    assert set(first.changes.index) == set(np.random.default_rng(0).permutation(64)[:16])
    second = analyze(run).row(0).context_sensitivity(top_k=16, max_evaluations=16, random_state=1)
    assert set(first.changes.index) != set(second.changes.index)


@pytest.mark.parametrize(
    "params",
    [
        {"row_positions": [1], "top_k": 2},
        {"row_positions": [1, 2], "max_evaluations": 1},
        {"top_k": 2, "max_evaluations": 1},
        {"top_k": True},
        {"max_evaluations": 0},
        {"random_state": -1},
    ],
)
def test_invalid_search_rejected_before_replay(params):
    row = analyze(planted()).row(1)
    with pytest.raises(ValueError):
        row.context_sensitivity(**params)
    assert row.usage()["subset_fits"] == 0


def test_summary_uses_every_valid_check_and_threshold_is_inclusive():
    batch = analyze(planted(4))
    row = batch.row(0)
    result = row.context_sensitivity(top_k=1, threshold=32)
    assert result.prediction == 32
    assert result.prediction_range == pytest.approx((0, 128 / 3))
    assert result.max_abs_change == 32
    assert result.most_influential_position == 1
    assert result.threshold_crossings == 1
    assert result.search_complete
    assert result.removals.crossed_threshold.tolist() == [True]
    assert row.estimate_cost("context_sensitivity", top_k=1)["subset_fits"] == 0
    other = row.context_sensitivity(top_k=1, threshold=128 / 3)
    assert len(other.removals) == 1 and other.threshold_crossings == 3
    assert other.removals.crossed_threshold.tolist() == [False]
    assert row.to_dict()["context_sensitivity"]["threshold_crossings"] == 3
    assert result.plot()._data["contextCoverage"]["crossings"] == 1
    assert row.dashboard()._data["contextCoverage"]["crossings"] == 3


def test_default_budget_is_a_seeded_individual_sample():
    row = analyze(planted(200)).row(0)
    result = row.context_sensitivity()
    assert result.method == "sample" and result.n_groups == 0
    assert result.n_rows_checked == 32 and result.n_context_rows == 200
    assert result.threshold_crossings is None and not result.search_complete
    assert result.changes.index.tolist() == sorted(
        np.random.default_rng(0).choice(200, 32, replace=False)
    )
    assert row.estimate_cost("context_sensitivity")["subset_fits"] == 0


def test_unavailable_and_constant_results_are_distinct():
    run = planted(4)

    def fail(features, labels):
        raise ValueError("unavailable")

    row = analyze(replace(run, refit=fail)).row(0)
    bad = row.context_sensitivity(threshold=1)
    assert bad.max_abs_change is bad.prediction_range is bad.threshold_crossings is None
    assert not bad.search_complete and bad.n_invalid_rows == 4
    assert bad.removals.crossed_threshold.isna().all()
    assert bad.to_dict()["removals"]["data"][0][-1] is None
    constant = Fit(ContextMean()).fit(run.queries, pd.Series([1, 1])).run(run.queries)
    stable = analyze(constant).row(0).context_sensitivity(threshold=1)
    assert stable.max_abs_change == stable.threshold_crossings == 0
    assert stable.most_influential_position is None and stable.search_complete


def test_only_sensitivity_is_exposed():
    import causilo_explainer as cx

    row = analyze(planted(4)).row(0)
    for name in ("context_effects", "context_contributions"):
        assert not hasattr(row, name)
        with pytest.raises(ValueError, match="Unknown analysis"):
            row.estimate_cost(name)
    assert not hasattr(cx, "ContextEffects") and not hasattr(cx, "ContextContributions")
    assert isinstance(row.context_sensitivity(), cx.ContextSensitivity)
