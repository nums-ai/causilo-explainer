"""Verify constrained recommendations with independent direct replays."""

from itertools import count, product

import pandas as pd
import pytest

from causilo_explainer.analysis import analyze

from ._fixtures import Fit


def sample():
    calls = []

    class Plan:
        task = "regression"

        def prepare(self, X, y):
            def score(rows):
                calls.append(tuple(rows.iloc[0]))
                return 2 * rows.x + rows.y + rows.tier.eq("plus") * 3

            return score

    df = pd.DataFrame(
        {"x": [0], "y": [0], "tier": pd.Categorical(["basic"], categories=["basic", "plus"])},
        index=["customer"],
    )
    run = Fit(Plan()).fit(df, pd.Series([0])).run(df)
    calls.clear()
    return analyze(run), calls


def test_step_cost_joint_rule_and_cached_replay():
    a, calls = sample()
    rules = {
        "tier": {"mutable": False},
        "x": {"min": 0, "max": 3, "step": 1, "cost": 10},
        "y": {"min": 0, "max": 6, "step": 2},
    }
    result = a.counterfactuals(
        target=6,
        direction="at_least",
        constraints=rules,
        validate_edit=lambda q: (q.x + q.y <= 6),
        top_k=20,
    )
    expected = {(x, y, "basic") for x, y in product(range(4), range(0, 7, 2)) if 0 < x + y <= 6}
    assert set(calls) == expected
    assert result.n_rejected == 15 - len(expected)
    assert result.n_evaluations == len(calls) == len(expected)
    assert result.search_complete
    assert result.candidates[0].changes == {"y": 6}
    assert result.candidates[0].cost == 1
    assert result.to_dataframe().cost.is_monotonic_increasing
    assert len(result.candidates) == sum(2 * x + y >= 6 for x, y, _ in expected)
    for candidate in result.candidates:
        assert a.what_if(candidate.changes).prediction == candidate.prediction >= 6
    assert len(calls) == len(expected)
    assert result.plot()._data["search"]["rejected"] == result.n_rejected


def test_diversity_and_category_inclusion():
    a, calls = sample()
    result = a.counterfactuals(
        target=1,
        direction="at_least",
        diverse=True,
        top_k=3,
        constraints={"x": {"values": [1, 2, 3, 4]}, "tier": {"values": ["basic", "plus"]}},
    )
    assert [set(c.changes) for c in result.candidates] == [{"x"}, {"tier"}, {"x", "tier"}]
    assert result.plot()._data["search"]["diverse"]
    assert len(calls) == result.n_evaluations == 9
    with pytest.raises(ValueError, match="category"):
        a.counterfactuals(target=1, constraints={"tier": {"values": ["wrong"]}})


def test_fair_single_edits_then_joint_search_order_and_budget():
    grid = {"tier": ["plus"], "x": [8, 4, 1, 2, 3, 5, 6, 7], "y": [1, 5]}
    first, calls = sample()
    result = first.counterfactuals(
        target=21, direction="at_least", allowed_values=grid, max_evaluations=6
    )
    assert calls[:3] == [(1, 0, "basic"), (0, 1, "basic"), (0, 0, "plus")]
    assert any(x and tier == "plus" for x, _, tier in calls)
    assert not result.search_complete and result.n_evaluations == 6
    other, again = sample()
    other.counterfactuals(
        target=21, direction="at_least", allowed_values=dict(reversed(grid.items())), max_evaluations=6
    )
    assert again == calls
    full = first.counterfactuals(target=21, direction="at_least", allowed_values=grid)
    assert full.n_evaluations == len(calls) == 9 * 3 * 2 - 1
    assert len(set(calls)) == len(calls)
    assert full.search_complete and full.candidates[0].changes == {"x": 8, "y": 5}


def test_floating_grid_endpoint_and_invalid_original():
    a, calls = sample()
    result = a.counterfactuals(
        target=0.6,
        constraints={"x": {"min": 0, "max": 0.3, "step": 0.1}},
        validate_edit=lambda q: q.x.ge(0.3),
    )
    assert result.original_valid is False
    assert result.n_rejected == 2
    assert calls == [(0.3, 0, "basic")]
    assert result.candidates[0].changes == {"x": 0.3}
    assert not result.plot()._data["search"]["originalValid"]


def test_rejections_consume_budget_and_invalid_validator_never_scores():
    a, calls = sample()
    none = a.counterfactuals(
        target=7,
        direction="at_least",
        allowed_values={"x": range(60)},
        validate_edit=lambda q: q.x.lt(0),
        max_evaluations=4,
    )
    assert not calls and none.n_evaluations == 0 and none.n_rejected == 4
    assert not none.search_complete
    with pytest.raises(ValueError, match="aligned"):
        a.counterfactuals(target=7, allowed_values={"x": [4]}, validate_edit=lambda q: pd.Series([True]))
    assert not calls


@pytest.mark.parametrize(
    "rule",
    [
        {"mutable": False},
        {"mutable": False, "values": [2]},
        {"mutable": 1},
        {"step": 1},
        {"min": 0, "max": 2, "step": -1},
        {"min": 2, "max": 1},
        {"min": 1, "max": 1e10, "step": 0.01},
        {"min": 0, "max": 4, "cost": 0},
        {"min": 0, "max": 4, "values": [1]},
        {"values": count()},
        {"values": [1], "unrecognized": 1},
        {"values": [float("inf")]},
    ],
)
def test_invalid_domain_fails_before_inference(rule):
    a, calls = sample()
    with pytest.raises(ValueError):
        a.counterfactuals(target=1, constraints={"x": rule})
    assert not calls
