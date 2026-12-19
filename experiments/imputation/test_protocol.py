import numpy as np
import pandas as pd

from .common import Run
from .policy import select
from .report import report


def test_oof_excludes_validation():
    x = pd.DataFrame({"v": np.arange(60)})
    y = x.v.copy()
    seen = []

    def evaluate(run, a, b, u, v, metric, m, seed):
        assert set(a.index).isdisjoint(b.index)
        assert a.index.equals(u.index) and b.index.equals(v.index)
        if m == "native":
            seen.extend(b.index)
        return {"loss": {"native": 1.0, "median": 0.99, "indicator": 0.8}[m]}

    winner, info = select(
        None,
        x,
        y,
        "rmse",
        ("original", "original"),
        0,
        ["native", "median", "indicator"],
        evaluate,
        lambda a, b, p, s: b,
    )
    assert winner == "indicator" and sorted(seen) == list(range(60))
    assert len(info["oof"]["native"]) == 3


def test_training_defaults():
    x = pd.DataFrame({"x": [1.0, 3.0, np.nan], "c": ["a", "a", None]})
    q = pd.DataFrame({"x": [100.0, np.nan], "c": ["unseen", None]})
    a, b = Run().complete(x, q, "median")
    assert a.x.iloc[2] == 2 and list(b.x) == [100.0, 2.0]
    assert list(b.c) == ["unseen", "a"] and q.isna().sum().sum() == 2


def test_oracle(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [
        dict(dataset="a", shift="mcar", method=m, seed=0, mask="a", loss=i + 1)
        for i, m in enumerate(["native", "median", "indicator", "pr12", "multiple"])
    ]
    pd.DataFrame(rows).to_json(path, lines=True, orient="records")
    result = report(path, "rq2")
    assert result["mcar"]["oracle_vs_native"]["mean"] == 0


def test_panels():
    from .holdout import dropout, panels

    x = pd.DataFrame(np.random.default_rng(0).normal(size=(90, 15)))
    groups = panels(x[:60])
    assert np.bincount(groups).min() >= 2
    query = dropout(x[:60], x[60:], 20)
    assert query.isna().sum(axis=1).between(2, 11).all()
    assert not x.isna().any().any()
