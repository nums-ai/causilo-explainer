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
    bound = row.estimate_cost("context_effects", **options)
    assert bound["subset_fits"] == 24 and bound["rows_scored"] == 48
    assert not refits
    result = row.context_effects(**options)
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
    assert other.estimate_cost("context_effects", **options)["subset_fits"] == 0
    assert other.context_effects(**options).changes.iloc[0] == -1
    assert other.context_effects([125]).changes.iloc[0] == -1
    assert len(refits) == 24
    exhaustive = other.context_effects(top_k=1, max_evaluations=128)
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
    subset = row.context_effects(top_k=5, max_evaluations=19)
    assert subset.n_invalid_groups == subset.n_groups > 0
    assert not subset.search_complete
    full = row.context_effects(top_k=80)
    assert full.n_invalid_rows == 1
    assert full.removals.error.iat[-1] == "unsupported subset"
    assert full.to_dict()["removals"]["data"][-1][1] is None


def test_moderate_context_spends_the_budget_on_single_rows_in_seeded_order():
    run = planted(64)
    first = analyze(run).row(0).context_effects(top_k=16, max_evaluations=16)
    assert (first.n_rows_checked, first.n_groups) == (16, 0)
    assert not first.search_complete
    assert set(first.changes.index) == set(np.random.default_rng(0).permutation(64)[:16])
    second = analyze(run).row(0).context_effects(top_k=16, max_evaluations=16, random_state=1)
    assert set(first.changes.index) != set(second.changes.index)


def test_context_shapley_limits_count_unique_nonfull_subsets_and_reuse_work():
    batch = analyze(planted(8))
    row = batch.row(0)
    options = dict(reference_positions=[0, 1, 2, 3])
    bound = row.estimate_cost("context_contributions", **options)
    assert bound["subset_fits"] == 15
    assert bound["rows_scored"] == 30
    with pytest.raises(ValueError, match="max_evaluations"):
        row.context_contributions(**options, max_evaluations=14)
    first = row.context_contributions(**options, max_evaluations=15)
    assert first.n_evaluations == 15
    first.contributions.iloc[0] = -12345
    other = batch.row(0)
    assert other.estimate_cost("context_contributions", **options)["subset_fits"] == 0
    assert other.context_contributions(**options).contributions.iloc[0] != -12345
    sampled = row.estimate_cost("context_contributions", n_permutations=2, **options)
    assert sampled["subset_fits"] == 7
    assert row.context_contributions(**options, n_permutations=2).n_evaluations <= 7
    with pytest.raises(ValueError, match="reference_positions"):
        row.estimate_cost("context_contributions")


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
        row.context_effects(**params)
    assert row.usage()["subset_fits"] == 0
