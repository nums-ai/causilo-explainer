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


def test_deployment_uses_only_actual_rows(monkeypatch):
    from . import rq2

    x = pd.DataFrame({"v": [np.nan, 2.0, 3.0, 4.0, np.nan, 6.0]})
    seen = []

    def evaluate(run, a, b, u, v, metric, m, seed):
        pd.testing.assert_frame_equal(a, x.loc[a.index])
        pd.testing.assert_frame_equal(b, x.loc[b.index])
        if m == "native":
            seen.extend(b.index)
        return dict(loss=1.0)

    monkeypatch.setattr(rq2, "evaluate", evaluate)
    winner, _ = rq2.deployment_choice(None, x, pd.Series(range(len(x))), "rmse")
    assert winner == "native" and sorted(seen) == list(x.index)


def test_policy_failures_and_rates(tmp_path):
    import pytest

    path = tmp_path / "scores"
    rows = []
    for seed, loss in enumerate([0.8, 1.06, None]):
        for m, value in dict(
            native=1.0, median=0.9, indicator=1.2, pr12=1.0, multiple=1.0, policy=loss
        ).items():
            rows.append(
                dict(
                    dataset="a",
                    shift="mcar",
                    seed=seed,
                    method=m,
                    loss=value,
                    mask="same",
                    error=None if value else "test failure",
                )
            )
    pd.DataFrame(rows).to_json(path, lines=True, orient="records")
    out = report(path, "extended")
    assert out["policy_coverage"] == dict(expected=850, recorded=3, successful=2, failed=1, missing=847)
    p = out["mcar"]
    assert p["harm_over_5pct"]["policy"] == p["win_rate"]["policy"] == 0.5
    assert p["gain_vs_fixed"]["policy"]["mean"] == pytest.approx(1 - 0.93 / 0.9)
    assert p["regret_native_units"]["policy"]["mean"] == pytest.approx(0.03)


def test_relative_regret_and_dataset_wins(tmp_path):
    import pytest

    path = tmp_path / "loss"
    rows = []
    for seed, (best, policy) in enumerate([(0.5, 0.75), (0, 0.8)]):
        for m, value in dict(
            native=1.0, median=best, indicator=1.0, pr12=1.0, multiple=1.0, policy=policy
        ).items():
            rows.append(dict(dataset="a", shift="example", seed=seed, method=m, loss=value, mask="a"))
    for seed, policy in enumerate([0.99, 0.99, 1.2]):
        for m, value in dict(
            native=1.0, median=0.99, indicator=1.0, pr12=1.0, multiple=1.2, policy=policy
        ).items():
            rows.append(dict(dataset="b", shift="wins", seed=seed, method=m, loss=value, mask="b"))
    pd.DataFrame(rows).to_json(path, lines=True, orient="records")
    out = report(path, "extended")
    assert out["example"]["regret"]["policy"]["mean"] == pytest.approx(0.5)
    assert out["example"]["excluded_zero_best"]["policy"] == 1
    assert out["wins"]["win_rate"]["policy"] == pytest.approx(2 / 3)
    assert out["wins"]["dataset_win_rate"]["policy"] == 0


def test_query_mask_only_selection():
    import pytest

    from .batch_policy import choose

    x = pd.DataFrame({"c": [1.0, 2.0, np.nan] * 6, "d": range(18)})
    y = pd.Series(range(len(x)))
    q = pd.DataFrame({"c": [42.0, 9.0], "d": [np.nan, np.nan]})
    seen = []

    def score(run, a, b, u, v, metric, m, seed):
        pd.testing.assert_frame_equal(a, x.loc[a.index])
        assert b.d.isna().all()
        assert b.c.equals(x.loc[b.index, "c"])
        seen.append(b.index.tolist())
        return {"loss": 1 if m == "native" else 0.8}

    result = choose(None, x, y, q.isna(), "rmse", score)
    assert result[0] == "pr12"
    assert choose(None, x, y, (q * -123).isna(), "rmse", score) == result
    assert choose(None, x, y, q.fillna(1).isna(), "rmse", score)[0] == "native"
    assert len(seen) == 12
    with pytest.raises(ValueError):
        choose(None, x, y, q, "rmse", score)


def test_mask_thinning():
    from .batch_policy import resample

    rng = np.random.default_rng(42)
    clean = pd.DataFrame(np.ones((10000, 8)))
    target = rng.random(clean.shape) < 0.3
    base = clean.mask(rng.random(clean.shape) < 0.3)
    raw = resample(base, target, 11, False)
    fixed = resample(base, target, 11, True)
    assert abs(raw.isna().values.mean() - 0.51) < 0.01
    assert abs(fixed.isna().values.mean() - 0.30) < 0.01
    assert (fixed.isna() | base.notna()).all().all()
    full = clean * np.nan
    pd.testing.assert_frame_equal(resample(full, target, 11, True), full)
    pd.testing.assert_frame_equal(resample(clean, target, 11, True), resample(clean, target, 11, False))
    shifted = resample(
        clean.mask(rng.random(clean.shape) < 0.1), rng.random(clean.shape) < 0.5, 11, True
    )
    assert abs(shifted.isna().values.mean() - 0.50) < 0.01


def test_replay_requires_matching_query_masks():
    import pytest

    from .replay import replay

    key = dict(dataset="a", seed=0, shift="mcar10-mcar10", split="s", mask="m")
    choices = pd.DataFrame([{**key, "selected": "pr12", "seconds": 3.0}])
    scores = pd.DataFrame(
        [
            {**key, "method": "pr12", "seconds": 1.0, "loss": 1.2},
            {**key, "method": "native", "seconds": 0.5, "loss": 1.0},
        ]
    )
    p = replay(choices, scores).iloc[-1]
    assert p.loss == 1.2 and p.seconds == 4 and p.method == "policy"
    with pytest.raises(ValueError):
        replay(choices.assign(mask="other"), scores)


def test_context_assignment():
    from .holdout import align_context

    x = pd.DataFrame(np.ones((20, 3)))
    x.iloc[0, 2] = np.nan
    labels = pd.Series([0, 1] * 10)
    hidden = np.array([[True, False, False], [False, True, False], [False, True, False]])
    z = align_context(x, labels, hidden, 20)
    assert pd.isna(z.iloc[0, 2])
    for label in [0, 1]:
        assert z[labels == label].isna().sum().tolist()[:2] == [3, 7]
    pd.testing.assert_frame_equal(z, align_context(x, labels, hidden, 20))


def test_inductive_query_only_targets(monkeypatch):
    import sys
    from types import SimpleNamespace

    from .adapter import ColumnBatch

    x = pd.DataFrame({"v": [1.0, 2.0, np.nan], "label": ["a", "b", "b"]}, index=[4, 6, 7])
    q = pd.DataFrame({"v": [np.nan, 7.0], "label": ["a", None]}, index=[10, 11])

    class Estimator:
        def fit_batched(self, train):
            for c, (features, labels) in train.items():
                assert c not in features and features.index.equals(x[c].dropna().index)
                assert labels.index.equals(features.index)

        def predict_batched(self, query):
            for c, rows in query.items():
                assert c not in rows and rows.index.equals(q.index[q[c].isna()])
            return {c: [1] for c in query}

    def fake(**kw):
        return Estimator()

    monkeypatch.setitem(
        sys.modules, "causilo", SimpleNamespace(CausiloClassifier=fake, CausiloRegressor=fake)
    )
    run = Run()
    run.backend = lambda kind: SimpleNamespace(model_options={})
    out = ColumnBatch().predict(run, x, [1], 1, query_frame=q)
    assert out.to_dict("list") == {"v": [1.0, 7.0], "label": ["a", "b"]}
    assert q.isna().sum().sum() == 2


def test_augmented_context_preserves_rows():
    from .supplement import augment

    x = pd.DataFrame({"v": [1.0, np.nan, 3.0], "other": [3.0, 2.0, 1.0]}, index=[6, 4, 7])
    y = pd.Series([10, 20, 30], index=x.index)
    a, b = augment(x, y, pd.DataFrame({"v": [True], "other": [False]}))
    pd.testing.assert_frame_equal(a.iloc[:3], x.reset_index(drop=True))
    assert a.v.iloc[3:].isna().all() and a.other.tolist() == [3.0, 2.0, 1.0, 3.0, 1.0]
    assert b.tolist() == [10, 20, 30, 10, 30]


def test_training_replay_uses_conditional_draws():
    from .replay import training_replay

    data = dict(dataset="a", split="s", seconds=3)
    choice = pd.DataFrame([dict(**data, seed=0, train="original", selected="multiple", train_hash="t")])
    row = dict(**data, seed=2, shift="original-block30", mask="m", method="multiple")
    pilot = pd.DataFrame([dict(**row, loss=1.0)])
    draws = pd.DataFrame([dict(**row, train_hash="t", loss=2.0)])
    result = training_replay(choice, pilot, draws)
    assert result.method.tolist() == ["multiple", "policy"]
    assert result.loss.tolist() == [2.0, 2.0] and result.seconds.tolist() == [3, 6]
    with np.testing.assert_raises(ValueError):
        training_replay(choice, pilot, draws.assign(train_hash="bad"))


def test_warm_pairing(tmp_path):
    rows = [
        dict(dataset="a", shift="mcar", method=m, seed=0, warm_seconds=[t] * 20)
        for m, t in zip(["chained_cached", "batch1", "batch8"], [4, 1, 2])
    ]
    path = tmp_path / "warm.jsonl"
    pd.DataFrame(rows).to_json(path, lines=True, orient="records")
    assert report(path, "warm")["warm"]["reduction"]["batch1"] == 0.75
    rows[0]["warm_seconds"].pop()
    pd.DataFrame(rows).to_json(path, lines=True, orient="records")
    with np.testing.assert_raises(ValueError):
        report(path, "warm")


def test_donors_observed_unanimity():
    from .donors import match

    x = np.array([[1, 2, 3, np.nan], [1, 2, 3, 4], [1, 2, 3, 5], [1, np.nan, 3, 6]], float)
    assert np.isnan(match(x, odds=0.01)).all()
    x[2, 3] = 4
    res = match(x, odds=0.01, chunk=1)
    assert res[0, 3] == 4 and np.isfinite(res).sum() == 1
    np.testing.assert_array_equal(res, match(x[::-1], odds=0.01)[::-1])


def test_donor_validation_ignores_hidden_values():
    from .donors import match

    rows = np.repeat(np.arange(16, dtype=float), 2)
    x = np.tile(rows[:, None], (1, 5))
    x[0, 0] = np.nan
    assert match(x, validate=True)[0, 0] == 0
    x[1::2, 0] += 1
    assert np.isnan(match(x, validate=True)[0, 0])


def test_inductive_partition():
    import json
    from collections import Counter

    from .inductive import ROOT, shard

    tasks = json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    names = [t["dataset_name"] for t in tasks if t["eligible"]]
    assert len(set(names)) == 34
    assert Counter(map(shard, names)) == dict(pilot=8, regular=17, large=7, wide=2)


def test_numeric_budget():
    from .budget import plan

    x = pd.DataFrame({"constant": [1.0] * 12, "a": range(12), "b": range(12), "c": [0.0] * 11 + [100.0]})
    x.loc[4, :] = np.nan
    pred, selected, robust = plan(x, 0.25)
    assert len(selected) == 1 and selected[0] in (1, 2)
    assert robust[3] and pred[4, 3] == 0
    assert np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[x.notna()], x.to_numpy()[x.notna()])


def test_extension_is_disjoint():
    from .expand import conditions
    from .rq2 import EXTRA

    assert len(list(conditions("regular", 10))) == 25
    assert len(list(conditions("pilot", 10))) == 9
    assert len(list(conditions("pilot", 9))) == 12
    assert all((a, b) in EXTRA or b == "block30" for _, a, b in conditions("pilot", 9))


def test_mask_gate():
    from .gate import route

    train = pd.DataFrame(np.zeros((20, 5)))
    q = train.copy()
    q.iloc[:10, :2] = np.nan
    assert route(train.isna(), q.isna()) == "augmented"
    assert route(q.isna(), q.isna()) == "native"
    assert route(q.isna(), train.isna()) == "native"
    assert route(train.isna(), (q + 123).isna()) == "augmented"
    with np.testing.assert_raises(ValueError):
        route(train.isna(), q)


def test_numeric_fixed_is_global():
    from .paired import compare_numeric

    rows = pd.DataFrame(
        [
            dict(dataset=str(i), seed=0, shift="mcar", method=m, nrmse=v, mask="m", table="t")
            for i, values in enumerate([[1, 3, 1.5], [2, 1, 1.5]])
            for m, v in zip(["a", "b", "candidate"], values)
        ]
    )
    result = compare_numeric(rows, ["a", "b"], ["candidate"])
    assert result["fixed"] == "a" and result["candidates"]["candidate"]["relative_gap"] == 0
    rows.loc[0, "mask"] = "bad"
    with np.testing.assert_raises(ValueError):
        compare_numeric(rows, ["a", "b"], ["candidate"])


def test_budget_exits_cleanly(tmp_path, monkeypatch):
    import sys

    from . import numeric

    monkeypatch.setattr(numeric, "ROOT", tmp_path)
    (tmp_path / "missbench_manifest.json").write_text('{"datasets":[],"patterns":[]}')
    monkeypatch.setattr(sys, "argv", ["numeric", "budget", str(tmp_path)])
    numeric.main()


def test_specialist_signature():
    from .specialist import signature

    x = pd.DataFrame(np.zeros((100, 6)))
    q = x.copy()
    q.iloc[:60, :3] = np.nan
    np.testing.assert_array_equal(signature(x.isna(), q.isna()), [1, 1, 1, 0, 0, 0])
    assert signature(q.isna(), q.isna()) is None
    assert signature(x.isna(), x.isna()) is None
    assert signature(x.isna(), pd.DataFrame(True, columns=x.columns, index=x.index)) is None


def test_hybrid_route():
    from .hybrid import decision

    train = pd.DataFrame(False, index=range(100), columns=range(12))
    rng = np.random.default_rng(42)
    q = pd.DataFrame(rng.random(train.shape) < 0.35)
    assert decision(train, q) == "blend"
    assert decision(q, q) == "native"
    assert decision(pd.DataFrame(rng.random(train.shape) < 0.1), q) == "native"
    mask = train.copy()
    mask.iloc[:50, :6] = True
    assert decision(train, mask) == "specialist"


def test_train_only_representations():
    from .features import transform

    a = pd.DataFrame(
        {
            "a": np.arange(1.0, 31.0),
            "b": np.arange(1.0, 31.0) * 2,
            "c": pd.Categorical([1.0, 2.0, 3.0] * 10),
        }
    )
    q = a.iloc[:2].copy()
    q.loc[0, "a"] = np.nan
    q.loc[1, "a"] = 1e5
    for variant in ("nominal", "rank", "ratio", "robust"):
        x, y = transform(a, q, variant)
        ref, _ = transform(a, q.iloc[:1], variant)
        pd.testing.assert_frame_equal(x, ref)
        assert pd.isna(y.loc[0, "a"]) and x.c.iloc[0] == "1.0"
        if variant == "ratio":
            assert np.isnan(y.logratio_0.iloc[0])
            np.testing.assert_allclose(x.logratio_0, -np.log(2))
        if variant == "rank":
            assert y.a.iloc[1] == 1


def test_train_replay_rng_and_calls(monkeypatch):
    from . import common

    class Mock:
        def __init__(self, backend):
            self.backend = backend

        def fit(self, x, y):
            pass

        def predict(self, q):
            return pd.Series(self.backend.draw.random(len(q)), index=q.index)

    monkeypatch.setattr(common, "Predictor", Mock)
    monkeypatch.setenv("WEIGHTS", "/unused")
    x = pd.DataFrame({"a": [np.nan, 1.0, 2.0], "b": [1.0, np.nan, 3.0]})
    q = pd.DataFrame({"a": [np.nan, 8.0], "b": [np.nan, np.nan]})
    states = {}
    initial = Run()
    initial.training_states = states
    initial.complete(x, q.iloc[:1], "draw")
    replay = Run()
    replay.training_states = states
    actual = replay.complete(x, q, "draw")
    reference = Run().complete(x, q, "draw")
    for a, b in zip(actual, reference):
        pd.testing.assert_frame_equal(a, b)
    assert replay.training_hits == 1 and replay.calls == 2 and initial.calls == 4
    with np.testing.assert_raises(ValueError):
        replay.complete(x + 1, q, "draw")


def test_boolean_class_order():
    from .rq2 import aligned_probabilities

    labels = pd.Series([True, False])
    p = pd.DataFrame({True: [0.8, 0.1], False: [0.2, 0.9]})
    np.testing.assert_array_equal(aligned_probabilities(p, labels), [[0.2, 0.8], [0.9, 0.1]])
    with np.testing.assert_raises(ValueError):
        aligned_probabilities(p.iloc[:, :1], labels)


def test_affine_training_only():
    from .affine import recover

    a = np.arange(125, dtype=float)
    x = pd.DataFrame(dict(a=a, b=a * 2 + 3, c=a**2))
    x.loc[5, "b"] = np.nan
    q = pd.DataFrame(dict(a=[1.0, 1000.0, np.nan], b=[np.nan, np.nan, 9.0], c=[2.0, 1.0, 1.0]))
    train, pred = recover(x, q)
    np.testing.assert_allclose(train.b[5], 13)
    np.testing.assert_allclose(pred.b[0], 5)
    assert np.isnan(pred.b[1])
    np.testing.assert_allclose(pred.a[2], 3)
    pd.testing.assert_frame_equal(pred.where(q.notna()), q)
    pd.testing.assert_frame_equal(train, recover(x, q * 0)[0])


def test_row_confidence():
    from .confidence import calibrate

    p = np.array([[0.95, 0.05], [0.95, 0.05]])
    rates = np.array([0.0, 0.6])
    for w in (-0.4, 0.2):
        out = calibrate(p, rates, np.array([0.5, 0.5]), w, False)
        np.testing.assert_allclose(out[0], p[0])
        np.testing.assert_allclose(out.sum(axis=1), 1)
        assert out[1, 0] < 0.95
    np.testing.assert_allclose(calibrate(np.array([4.0, 4.0]), rates, 2, 0.2, True), [4.0, 3.6])


def test_disjoint_wide_plan():
    from .wide import plan

    cases = list(plan(False)) + list(plan(True))
    assert len({item[:4] for item in cases}) == len(cases)
    recon = [(s, a, m) for s, a, b, m, r, d in cases if r]
    assert len(recon) == 33 and (0, "mcar10", "pr12") not in recon
    down = [(s, a, b, m) for s, a, b, m, r, d in cases if d]
    assert len(down) == 125 and {v[-1] for v in down} == {
        "pr12",
        "median",
        "augmented",
        "indicator",
        "multiple",
    }


def test_binary_encoding():
    from .binary import encode

    x = np.array([[0.0, 1.0, np.nan, 0.0], [0.0, 1.0, np.nan, 1.0]])
    q = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, np.nan, np.nan]])
    a, b = encode(x, q)
    np.testing.assert_equal(a, [[0.0, 0.0, np.nan, 0.0], [0.0, 0.0, np.nan, 1.0]])
    np.testing.assert_equal(b, [[np.nan, 0.0, np.nan, 1.0], [0.0, np.nan, np.nan, np.nan]])


def test_shared_completion_keys():
    from .paired import wide_part
    from .wide import plan

    rows = pd.DataFrame(
        [(seed, a + "-" + b, m, r, d) for seed, a, b, m, r, d in plan(False)],
        columns=["seed", "shift", "method", "recon", "down"],
    )
    assert len(wide_part(rows, "recon")) == 33
    assert len(wide_part(rows, "down")) == 100
    rows.loc[rows.recon, "shift"] = "original-block30"
    with np.testing.assert_raises(ValueError):
        wide_part(rows, "recon")


def test_half_augmentation_preserves_context():
    from .supplement import augment

    x = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0)})
    y = x.a.copy()
    z, u = augment(x, y, x.notna(), half=True)
    pd.testing.assert_frame_equal(z.iloc[:20], x)
    assert len(z) == len(u) == 30
    assert z.iloc[20:].isna().all().all()


def test_peer_excludes_own_target_and_missingness():
    from .peer import encode

    table = np.column_stack([np.arange(20, dtype=float), np.arange(20) % 3])
    features, _ = encode(table, [1])
    for j in range(2):
        changed = table.copy()
        changed[0, j] = np.nan
        changed[1, j] = changed[2, j]
        updated, _ = encode(changed, [1])
        np.testing.assert_array_equal(updated[j], features[j])
        assert not np.array_equal(updated[1 - j], features[1 - j])


def test_network_blend_mixed_targets(monkeypatch):
    import sys
    from types import SimpleNamespace

    from .adapter import CalibratedBatch

    class Stub:
        def __init__(self, **opts):
            pass

        def fit_batched(self, contexts):
            self.classes_batched_ = {"b": [0, 1]}

        def predict_batched(self, queries):
            return {"a": np.array([4.0])}

        def predict_proba_batched(self, queries):
            return {"b": np.array([[0.7, 0.3]])}

    monkeypatch.setitem(
        sys.modules, "causilo", SimpleNamespace(CausiloRegressor=Stub, CausiloClassifier=Stub)
    )
    x = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20) % 2})
    x.loc[0] = np.nan
    run = SimpleNamespace(fit=0, backend=lambda kind: SimpleNamespace(model_options={}))
    mixes = CalibratedBatch().predict(run, x, [1], peer={0: np.array([6.0]), 1: np.array([[0.0, 1.0]])})
    np.testing.assert_allclose(mixes["equal"][0], [5.0, 1.0])
    np.testing.assert_allclose(mixes["light"][0], [4.4, 0.0])


def test_fold_veto():
    from .stability import veto

    assert veto("pr12", {"pr12": [1.1, 0.1, 1.1], "native": [1.0, 1.0, 1.0]}) == "native"
    assert veto("pr12", {"pr12": [0.9, 0.8, 0.7], "native": [1.0, 1.0, 1.0]}) == "pr12"
    assert veto("native", {}) == "native"


def test_tree_missing_and_unknown_levels():
    from .blend import tree

    x = pd.DataFrame({"a": np.arange(90, dtype=float), "b": ["a", "b", np.nan] * 30})
    q = pd.DataFrame({"a": [np.nan, 1.0], "b": ["new", np.nan]})
    y = pd.Series(np.arange(len(x)))
    assert np.isfinite(tree(x, q, y, True)).all()
    np.testing.assert_allclose(tree(x, q, y % 2 == 0, False).sum(axis=1), 1.0)


def test_projection_uses_only_own_row_and_training_masks():
    from .projection import groups

    x = pd.DataFrame(np.ones((6, 5)), columns=list("abcde"))
    x.loc[0, ["a", "b"]] = np.nan
    x.loc[1, "e"] = np.nan
    q = x.iloc[2:4].copy()
    q.loc[2, ["a", "b", "c", "e"]] = np.nan
    q.loc[3, "a"] = np.nan

    def decision(frame):
        return [drop for c, drop, rows in groups(x, frame) if c == "a" and 2 in rows]

    assert decision(q) == decision(q.loc[[2]]) == [("b", "c")]
    assert [drop for c, drop, rows in groups(x, q) if c == "a" and 3 in rows] == [()]


def test_projection_replay_validates_key():
    from .projection_report import compare

    row = dict(
        dataset="table",
        shift="gap",
        seed=0,
        device="cpu",
        split="s",
        mask="m",
        method="observed",
        nrmse=2.0,
        macro_f1=0.3,
    )
    base = pd.DataFrame([row, dict(row, seed=1)])
    updates = pd.DataFrame([dict(row, projected=0), dict(row, seed=1, nrmse=1.0, projected=5)])
    assert compare(base, updates).nrmse.tolist() == [2.0, 1.0]
    with np.testing.assert_raises(ValueError):
        compare(base, updates.assign(mask="wrong"))


def test_joint_training_encoding_ignores_queries():
    from .joint import encode

    x = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": ["x", "y", "y"]})
    q = pd.DataFrame({"a": [np.nan, 1.0], "b": ["new", np.nan]})
    z, y, owners, spec = encode(x, q)
    z2, y2, _, _ = encode(x, x)
    np.testing.assert_array_equal(z[: len(x)], z2[: len(x)])
    np.testing.assert_array_equal(y, y2)
    assert np.isnan(z[len(x), owners == 1][0])
    assert "new" not in spec[1][0]


def test_conditional_handles_rare_and_new_levels():
    from .conditional import solve

    v = np.tile(np.arange(50), 6)
    x = pd.DataFrame(
        {
            "a": "label" + pd.Series(v).astype(str),
            "b": "code" + pd.Series(v).astype(str),
            "c": v * 1.0,
            "d": v * 2.0,
        }
    )
    q = x.iloc[-2:].copy()
    q["a"] = np.nan
    q["a"] = q.a.astype(object)
    q.iloc[0, 1] = "unknown"
    q["d"] = np.nan
    p, _ = solve(x, q, "cpu", 10.0)
    assert p["conditional"].iloc[1, 0] == "label49"
    assert p["conditional"].iloc[0, 1] == "unknown"
    np.testing.assert_allclose(p["conditional"].d, q.c * 2)


def test_tree_preserves_supplied_values():
    from .neighborhood import solve

    v = np.arange(100, dtype=float)
    x = pd.DataFrame({"a": v, "b": v * 2, "c": np.where(v < 40, "a", "b")})
    q = x.iloc[:6].copy()
    q.loc[0, "a"] = np.nan
    q.loc[1, "c"] = np.nan
    out, count = solve(x, q, "cpu", 10.0)
    assert count == 2
    assert not out["trees"].isna().any().any()


def test_compact_budget_and_target_removal():
    from .compact import plan

    x = pd.DataFrame(np.nan, index=range(600), columns=list("abcd"))
    for i, c in enumerate(x):
        x.loc[:79, c] = i * 1000 + np.arange(80)
    q = x.iloc[80:120].copy()
    jobs = list(plan(x, q, max_targets=2, max_rows=60, max_queries=12))
    assert len(jobs) == 2
    for c, idx, a, y, b in jobs:
        assert a.shape == (60, 3) and b.shape == (12, 3)
        assert not np.isin(a, y).any()


def test_shortcut_uses_only_missingness():
    from .shortcut import route

    train = pd.DataFrame(np.zeros((100, 10), bool))
    test = train.copy()
    assert route(train, test) == ("native", None)
    test.iloc[:60, :5] = True
    action, lost = route(train, test)
    assert action == "project"
    assert lost.tolist() == [True] * 5 + [False] * 5
    dense = pd.DataFrame(np.random.default_rng(5).random(train.shape) < 0.3)
    assert route(train, dense)[0] == "half"
    assert route(dense, dense)[0] == "native"
    with np.testing.assert_raises(ValueError):
        route(train, test.astype(float))


def test_bounded_route_avoids_redundant_augmentation():
    from .router import choose

    train = pd.DataFrame(np.zeros((100, 512), bool))
    query = pd.DataFrame(np.random.default_rng(42).random(train.shape) < 0.3)
    assert choose(train, query) == "native"
    assert choose(train.iloc[:, :32], query.iloc[:, :32]) == "adaptive"


def test_bounded_budget_and_preservation():
    from .bounded import reconstruct

    x = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["m", "n", "n"]})
    q = pd.DataFrame({"a": [np.nan, 13.0], "b": ["new", np.nan]}, index=[8, 10])
    before = q.copy()
    out, stats = reconstruct(x, q, seconds=0.1)
    pd.testing.assert_frame_equal(q, before)
    assert stats["route"] == "median" and stats["observed_preserved"]
    assert out.to_dict("list") == {"a": [2.0, 13.0], "b": ["new", "n"]}
    for budget in [0, 291]:
        with np.testing.assert_raises(ValueError):
            reconstruct(x, q, seconds=budget)
    assert reconstruct(x, x)[1]["route"] == "identity"


def test_join_bounded_coverage_excludes_unmatched_and_failures():
    from .coverage import join, metrics

    row = dict(
        dataset="a",
        shift="mcar10",
        seed=0,
        mask="m",
        split="s",
        device="cpu",
        nrmse=0.6,
        accuracy=0.7,
        macro_f1=0.5,
    )
    base = pd.DataFrame([dict(row, method=k) for k in ("median", "observed", "pr12")])
    wide = pd.DataFrame([dict(row, dataset="b", method=k) for k in ("median", "bounded")])
    assert metrics(join(base, wide))["macro_f1"]["pairs"] == 2
    broken = wide.copy()
    broken.loc[1, "error"] = "Timeout"
    assert metrics(join(base, broken))["nrmse"]["pairs"] == 1
    wide.loc[0, "mask"] = "another"
    with np.testing.assert_raises(ValueError):
        join(base, wide)


def test_shared_gaps_uses_only_query_missingness():
    from .bounded import shared_gaps

    q = pd.DataFrame([[0, None, None], [1, None, None], [1, 1, 1]])
    np.testing.assert_array_equal(shared_gaps(q), [False, True, True])
    np.testing.assert_array_equal(shared_gaps(q * 10), shared_gaps(q))
    assert shared_gaps(q.fillna(1)) is None
    assert shared_gaps(q.iloc[:1]) is None
    assert shared_gaps(q.iloc[:, 1:]) is None
    q.iloc[0, 1] = 0
    assert shared_gaps(q) is None


def test_specialist_uses_only_query_mask():
    from .familiar import group

    x = pd.DataFrame({"strong": np.arange(100.0), "const": np.ones(100)})
    q = x.copy()
    q.loc[:19, "strong"] = np.nan
    a = group(x, q, x.strong, "rmse")
    b = group(x, q * 3, x.strong, "rmse")
    assert a[0] == b[0] == 0
    np.testing.assert_array_equal(a[1], b[1])
    assert group(x, x, x.strong, "rmse") is None


def test_strata_exclude_unavailable_input():
    from .stratify import partitions

    x = pd.DataFrame({"signal": np.arange(80.0), "constant": 1.0})
    q = x.copy()
    q.loc[:25, "signal"] = np.nan
    parts = list(partitions(x, q, x.signal, False))
    assert len(parts) == 2 and "signal" not in parts[0][0]
    assert pd.concat([b for _, b in parts]).index.equals(q.index)
    for a, b in parts:
        assert a.columns.equals(b.columns)


def test_frozen_group_replays_clean_and_shifted():
    from .frozen_group import eligible

    x = pd.DataFrame(np.ones((100, 6)))
    z = x.copy()
    z.iloc[::5, :] = np.nan
    assert eligible(z, z)
    assert not eligible(x, x)
    assert not eligible(x, z)
    assert not eligible(z, x)


def test_sampled_ranking_handles_ordered_labels():
    from .familiar import group

    y = pd.Series(np.arange(8192) >= 4096)
    x = pd.DataFrame({"signal": y.astype(float), "const": 1.0})
    q = x.copy()
    q.loc[:1000, "signal"] = np.nan
    assert group(x, q, y, "log_loss") is None
    assert group(x, q, y, "log_loss", sample=True)[0] == 0


def test_propensity_shift_same_counts_and_preserved_cells():
    from .context_shift import block, propensities, training_view

    x = pd.DataFrame({"a": np.tile(np.arange(100.0), 100), "b": np.tile(["a", "b"], 5000)})
    x.loc[0, "a"] = np.nan
    q = x.copy()
    q.loc[q.a >= 70, "a"] = np.nan
    q.loc[q.b == "b", "b"] = np.nan
    assert propensities(x.a, x.a) is None
    a, _, n = training_view(x, q, False)
    b, k, m = training_view(x, q, True)
    assert n == m and k == 2
    assert a.isna().sum().equals(b.isna().sum())
    assert b.a.isna()[x.a >= 70].mean() > a.a.isna()[x.a >= 70].mean()
    assert (b.isna() | b.eq(x)).all().all()
    assert b.isna().loc[0, "a"]
    assert block(x.isna()) is None
    np.testing.assert_array_equal(block(q.isna()), [False, True])


def test_latent_encoding_observed_only():
    from .latent import encode

    x = pd.DataFrame({"a": np.arange(100.0), "b": np.tile(["x", "y"], 50)})
    q = pd.DataFrame({"a": [np.nan, 11.0], "b": ["unknown", "y"]})
    encoded, owner = encode(x, q, [1])
    assert encoded[-2].sum() == 0
    assert encoded[-1, owner == 1].sum() == 1
    q.loc[0, "a"] = 100000
    changed, _ = encode(x, q, [1])
    np.testing.assert_array_equal(encoded[:-2], changed[:-2])


def test_ridge_diagonal_excludes_own_response():
    from .residual import leave_one_out

    rng = np.random.default_rng(42)
    z = rng.normal(size=(90, 5))
    y = rng.normal(size=(80, 2))
    p = leave_one_out(z, y, 10)
    y[2] += 300
    r = leave_one_out(z, y, 10)
    np.testing.assert_allclose(p[2], r[2], atol=1e-10)
    assert not np.allclose(p[-1], r[-1])


def test_reciprocal_mapping_checks_both_directions():
    from .reciprocal import correct

    a = pd.DataFrame({"c": list("abc" * 50), "s": list("xyz" * 50)}, dtype=object)
    q = a.iloc[:3].copy()
    q["c"] = None
    z, count = correct(a, q, q.fillna("a"), float("inf"))
    assert count == 2
    pd.testing.assert_frame_equal(z, a.iloc[:3])


def test_donor_views_preserve_observed_and_original_indices():
    from .donor_down import views

    train = pd.DataFrame({"c": ["a", "b", "c"], "z": [0.0, 1.0, 2.0]}, index=[11, 12, 13])
    q = pd.DataFrame({"c": ["x", None], "z": [np.nan, 4.0]}, index=[91, 92])
    result = views(train, q, np.array([[0, 1, 2], [1, 0, 2]]))
    assert result.c.tolist() == ["x", "b", "x", "c", "x", "c", "x", "c"]
    assert result.z.tolist() == [0.0, 4.0, 2.0, 4.0, 2.0, 4.0, 2.0, 4.0]
    assert q.index.tolist() == [91, 92] and q.z.isna().sum() == 1


def test_class_evidence_uses_non_target_sources():
    from .mixed_boost import distributions

    train = pd.DataFrame({"a": list("abc" * 50), "b": list("yzx" * 50)})
    q = train[:6].copy()
    q["a"] = None
    _, rows, levels, _, _, _, hard, best = next(distributions(train, q, q.fillna("b")))
    assert best > 0.9
    np.testing.assert_array_equal(levels.take(hard), train.a.iloc[rows])
    q["b"] = None
    assert next(distributions(train, q, q.fillna("b")))[-2].max() == -1


def test_wide_mixed_selection_and_preservation(monkeypatch):
    from . import mixed_dense
    from .bounded import reconstruct

    x = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 4.0, 5.0]})
    q = x.iloc[:1].copy()
    q.loc[0, "b"] = np.nan

    def solve(run, train, query, device, start, *, guard):
        return {"blended": query.fillna(4.0)}, {"tfm_targets": 3}

    monkeypatch.setattr(mixed_dense, "solve", solve)
    out, info = reconstruct(x, q, boost=True, reverse=True)
    assert info["route"] == "mixed_boost" and info["observed_preserved"]
    assert info["fallback"] == "base_on_unselected_cells"
    assert out.loc[0, "b"] == 4 and pd.isna(q.loc[0, "b"])
    assert reconstruct(x, q, boost=True, seconds=1)[1]["route"] == "median"

    def corrupt(*args, **kwargs):
        return {"blended": q.fillna(4.0) + 1}, {"tfm_targets": 128}

    monkeypatch.setattr(mixed_dense, "solve", corrupt)
    with np.testing.assert_raises(AssertionError):
        reconstruct(x, q, boost=True)


def test_shared_missing_ignores_constant_and_independent_masks():
    from .mixed_dense import shared_missing

    x = pd.DataFrame(np.ones((10, 6)))
    x.iloc[:, 0] = np.nan
    assert shared_missing(x) == 0
    for i in range(1, 4):
        x.iloc[i : i + 3, i] = np.nan
    assert shared_missing(x) == 1
    x.iloc[:, 2:4] = x.iloc[:, [1, 1]].to_numpy()
    assert shared_missing(x) == 3


def test_subgroup_decoding_preserves_classes_and_means():
    from .subgroups import encode

    x = pd.DataFrame({"v": np.arange(180.0)})
    y = np.tile(["a", "b"], 90)
    codes, decode = encode(x, y, True)
    assert len(decode) == 4
    np.testing.assert_array_equal(decode[codes].argmax(1), y == "b")
    for values in (x.v.to_numpy(), np.r_[0, np.ones(179)]):
        codes, means = encode(x, values, False)
        assert 1 < len(means) <= 16
        np.testing.assert_allclose(means[codes].mean(), values.mean())


def test_contrast_transform_independent_of_other_queries():
    from .contrasts import transform

    x = pd.DataFrame({"a": np.arange(128.0), "b": np.arange(128.0) * 2, "c": ["u", "v"] * 64})
    q = x.iloc[:3].copy()
    a, b = transform(x, q)
    assert x.shape[1] < a.shape[1] <= x.shape[1] + 6
    q.loc[0] = [np.nan, 99.0, "unseen"]
    c, d = transform(x, q)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b.iloc[1:], d.iloc[1:])
    pd.testing.assert_frame_equal(d[x.columns], q)


def test_contrast_audit_uses_sums_and_splits_at_quarters():
    from .contrasts import audit

    q = pd.DataFrame(np.triu(np.full((5, 4), np.nan)))
    y = pd.Series([1.0] * 5)
    scores = audit(np.zeros(5), np.ones(5), y, y, q, "rmse")
    assert [v["rows"] for v in scores.values()] == [1, 1, 1, 2]
    assert sum(v["before"] for v in scores.values()) == 5
    assert sum(v["after"] for v in scores.values()) == 0


def test_fixed_audit_dataset_wins_and_relative_regret():
    from .fixed_report import audit

    d = pd.DataFrame(
        dict(
            dataset="a",
            shift="s",
            seed=[0, 1, 2],
            native=1.0,
            median=0.5,
            indicator=0.8,
            pr12=0.8,
            multiple=0.8,
            adaptive=0.9,
            augmented=0.7,
            router=[0.99, 0.99, 1.2],
        )
    )
    result = audit(d)
    assert result["wins"] == 0 and result["fixed"] == "median"
    assert np.isclose(result["expanded_regret"]["mean"], (1.06 - 0.5) / 0.5)
    d.loc[1, "median"] = 0
    result = audit(d)
    assert result["zero_expanded"] == 1
    with np.testing.assert_raises(ValueError):
        audit(pd.concat([d, d]))


def test_projection_cover_disjoint_and_only_missing():
    from .cover_down import plan

    a = pd.DataFrame(False, index=range(100), columns=list("abcd"))
    q = a.copy()
    q.iloc[:60, :2] = True
    q.iloc[50:80, 2] = True
    groups = plan(a, q, np.array([0.4, 0.3, 0.2, 0.1]))
    assert len(groups) == 2
    assert np.stack([r for _, r in groups]).sum(0).max() == 1
    assert sum(r.sum() for _, r in groups) == 80
    for cols, rows in groups:
        assert q.iloc[rows, cols].all().all() and len(cols) < 4
    assert plan(a, a, np.ones(4)) == []


def test_support_prior_excludes_unseen_groups_and_roundtrips():
    from .support import posterior, vacancy

    a = pd.DataFrame({"z": np.repeat(np.arange(25), 4)})
    b = pd.DataFrame({"z": [2, 100, np.nan]})
    codes = np.tile(np.arange(4), 25)
    mask = vacancy(a, b, codes)
    assert mask[0].all() and not mask[1:].any()
    assert vacancy(a, b, np.tile([0, 0, 1, 2], 25)) is None
    order = np.array([2, 0, 1])
    v = np.array([[2.0, 2.0, 1.0], [0.0, 1.0, 1.0]])
    p = posterior(v, np.arange(3.0), order, None)
    np.testing.assert_allclose(p, [[2 / 3, 0, 1 / 3], [0, 1 / 3, 2 / 3]])
    occupied = np.array([[1, 0, 0], [0, 0, 0]], dtype=bool)
    reduced = posterior(v, np.arange(3.0), order, occupied)
    assert reduced[0, 0] < 0.1
    np.testing.assert_allclose(reduced.sum(1), 1)


def test_hierarchy_covers_every_level_and_keeps_numeric_mean():
    from .hierarchy import discrete_codes, partitions

    for k in range(2, 91):
        groups = partitions(np.arange(1, k + 1))
        assert len(groups) <= 10 and all(1 <= len(g) <= 10 for g in groups)
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(k))
    v = np.r_[np.zeros(100), np.arange(1, 21)]
    ids, means = discrete_codes(v)
    assert len(means) <= 10 and means[ids[0]] == 0
    np.testing.assert_allclose(means[ids].mean(), v.mean())
    assert discrete_codes(np.arange(128)) is None


def test_tilt_only_redistributes_new_numeric_gaps():
    from .tilt import alignment, reorder

    x = pd.DataFrame(dict(a=np.arange(300, dtype=float), b=np.arange(300), c=["x"] * 300))
    x.loc[:10, "a"] = np.nan
    mask = pd.DataFrame(np.repeat((np.arange(300) % 3 == 0)[:, None], 3, axis=1), columns=x.columns)
    assert alignment(x, mask) > 3
    original = x.mask(mask)
    high = reorder(x, original, 3)
    low = reorder(x, original, -3)
    assert high.b.mean() < low.b.mean()
    assert high.c.equals(original.c)
    assert high.isna().sum().equals(original.isna().sum())
    assert high.equals(x.mask(high.isna()))
    assert reorder(x, original, 0).equals(original)


def test_integrate_under_target_transform():
    from .tails import integrate, parameters

    x = np.r_[np.arange(100), 800.0]
    center, scale, heavy = parameters(x)
    assert heavy
    q = np.arcsinh((x - center) / scale)[None, :]
    mean, median, _ = integrate(q, x)
    np.testing.assert_allclose(mean, x.mean())
    np.testing.assert_allclose(median, np.median(x))
    mean, _, _ = integrate(np.array([[-1e20, 1e20]]), x)
    np.testing.assert_allclose(mean, 400)


def test_evidence_cross_fits_own_label_and_ignores_other_queries():
    from .encoding import encode

    x = pd.DataFrame(dict(a=np.arange(90.0), b=["r", "g", None] * 30))
    q = x.iloc[:3].copy()
    for classification in [False, True]:
        y = pd.Series(np.arange(len(x)) % 3 if classification else np.arange(len(x), dtype=float))
        a, b = encode(x, q, y, classification)
        y.iloc[1] = 2 if classification else 1e6
        c, _ = encode(x, q, y, classification)
        pd.testing.assert_series_equal(a.iloc[1], c.iloc[1])
        y.iloc[1] = 1
        alt = q.copy()
        alt.loc[0] = [777, "unseen"]
        d, e = encode(x, alt, y, classification)
        pd.testing.assert_frame_equal(a, d)
        pd.testing.assert_frame_equal(b.iloc[1:], e.iloc[1:])


def test_disjoint_context_ignores_every_context_label():
    from .encoding import split_context

    x = pd.DataFrame(dict(a=np.arange(120.0), b=["a", "b"] * 60))
    y = x.a.copy()
    a, b, u = split_context(x, x.iloc[:5], y, False, True)
    assert len(a) == 80 and a.index.equals(u.index)
    y.loc[a.index] += 10000
    c, d, _ = split_context(x, x.iloc[:5], y, False, True)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)


def test_geometry_train_fitted_order_and_gaps():
    from .geometry import transform

    x = pd.DataFrame(
        dict(a=np.arange(120.0), b=np.repeat(["B", "C", "A"], 40), c=np.repeat(np.arange(6), 20))
    )
    x.loc[10, "a"] = np.nan
    q = x.iloc[:20].copy()
    q.loc[0, "b"] = "new"
    a, b = transform(x, q)
    assert a.isna().equals(x.isna()) and b.b.isna().sum() == 1
    assert a.a.dropna().is_monotonic_increasing and a.b.nunique() == 3
    q.loc[0] = [1e12, "A", 1234]
    c, d = transform(x, q)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b.iloc[1:], d.iloc[1:])
    pd.testing.assert_frame_equal(a.iloc[1:20], b.iloc[1:])


def test_companion_uses_observed_levels_and_normalizes_bucket_mass():
    from types import SimpleNamespace

    from .companion import arrays, mass

    x = pd.DataFrame(dict(a=["z", None, "a"], b=[1.0, 2.0, 3.0]))
    q = pd.DataFrame(dict(a=["z", "new", None], b=[3.0, 1.0, 2.0]))
    train, test, cats = arrays(x, q)
    assert cats == [0] and train[0, 0] == test[0, 0] and np.isnan(test[1:, 0]).all()
    dist = SimpleNamespace(borders=np.array([-1.0, 0.0, 1.0, 2.0]), log_probs=np.log([[0.2, 0.3, 0.5]]))
    np.testing.assert_allclose(mass(dist, np.array([0.0, 2.0])), [[0.5, 0.5]])


def test_guarded_pool_reduces_extreme_peer_influence():
    from .companion import pool

    base = np.zeros(2)
    p = pool(base, np.array([0.1, 20.0]), "adaptive", 1.0)
    assert 0 < p[1] < p[0] < 0.1
    a = np.array([[1.0, 0.0], [0.5, 0.5]])
    b = np.array([[0.0, 1.0], [0.5, 0.5]])
    for rule in ("control", "fixed", "adaptive", "geometric"):
        p = pool(a, b, rule)
        assert np.isfinite(p).all() and p[0, 0] > p[0, 1] and p[1, 0] == p[1, 1]


def test_dual_observes_only_query_masks_for_augmentation(monkeypatch):
    from . import companion, specialist

    rng = np.random.default_rng(17)
    x = pd.DataFrame(rng.normal(size=(120, 6)))
    q = x.iloc[:60].mask(rng.random((60, 6)) < 0.3)
    y = x[0].copy()
    seen = []

    def peer(run, a, q, u, metric, *, members):
        seen.append((a, u))
        return np.zeros(len(q))

    monkeypatch.setattr(companion, "supervised", peer)
    monkeypatch.setattr(specialist, "predict", lambda run, x, q, *args, **kwargs: (np.ones(len(q)), 0))
    for view in (q, q * 12):
        pred, info = companion.dual(None, x, view, y, "rmse")
        assert info["action"] == "half" and np.allclose(pred["asymmetric"], 0.25)
    assert len(seen[0][0]) > len(x)
    pd.testing.assert_frame_equal(seen[0][0], seen[1][0])
    pd.testing.assert_series_equal(seen[0][1], seen[1][1])


def test_thin_keeps_labels_aligned_and_never_restores_gaps():
    from .companion import thin_context

    rng = np.random.default_rng(47)
    x = pd.DataFrame(rng.normal(size=(120, 5)), index=np.arange(120)[::-1])
    x.iloc[1::4, 0] = np.nan
    mask = pd.DataFrame(rng.random((100, 5)) < 0.55)
    a, _ = thin_context(x, mask)
    assert a.index.equals(x.index) and a.equals(x.mask(a.isna()))
    assert 0 < (a.isna() & x.notna()).any(axis=1).sum() <= 40
    assert thin_context(x, mask & False)[0].equals(x)


def test_probability_precision_and_robust_regression():
    from .precision import categorical, combine

    a = np.array([[0.5, 0.5], [0.8, 0.2]])
    b = np.array([[1.0, 0.0], [0.2, 0.8]])
    for p in categorical(a, b).values():
        assert (p >= 0).all()
        np.testing.assert_allclose(p.sum(1), 1)
    assert categorical(a, b)["precise"][0, 0] > 0.75
    p = combine(np.zeros(2), np.array([0.1, 100]), np.ones(2), np.ones(2), 1.0)
    assert p["precise"][1] < p["precise"][0]


def test_frozen_peer_eligibility_uses_only_observable_support():
    from .frozen_peer import eligible

    x = pd.DataFrame(np.ones((150, 8)))
    y = pd.Series(np.arange(len(x)) % 2)
    q = x.iloc[:80].mask(np.random.default_rng(12).random((80, 8)) < 0.3)
    assert eligible(x, q, y, "log_loss") and eligible(x, q * 51, y, "log_loss")
    assert not eligible(x, x, y, "rmse")
    assert not eligible(x, q, pd.Series(np.arange(150)), "log_loss")
    assert not eligible(pd.concat([x] * 60), q, y, "rmse")
    assert not eligible(pd.concat([x] * 10, axis=1), q, y, "rmse")


def test_protect_confident_native_probabilities():
    from .wide_peer import fuse

    a = np.array([[0.99999, 0.00001], [0.65, 0.35]])
    b = np.array([[0.4, 0.6], [0.25, 0.75]])
    p = fuse(a, b, 0.5)
    np.testing.assert_allclose(p[0], a[0])
    np.testing.assert_allclose(p[1], [0.45, 0.55])


def test_bounded_training_sample():
    from .tall_peer import sample

    y = pd.Series(["x"] * 9500 + ["y"] * 499 + ["z"], index=np.arange(10000) + 750)
    for reg in (True, False):
        idx = sample(y, reg)
        assert len(idx) == len(set(idx)) == 6144
        np.testing.assert_array_equal(idx, sample(y, reg))
        if not reg:
            assert y.iloc[idx].nunique() == 3
            assert abs(y.iloc[idx].eq("x").mean() - 0.95) < 0.001


def test_marginal_transport():
    from .precision import balance, redistribute

    samples = np.array([[0.0, 0.0, 1.0], [2.0, 3.0, 4.0]])
    support = np.arange(6.0)
    out = redistribute(samples, support)
    np.testing.assert_allclose(out["balanced"], [1, 4])
    np.testing.assert_allclose(redistribute(samples[::-1], support[::-1])["soft"], out["soft"][::-1])
    p = balance(np.array([[0.6, 0.4], [0.4, 0.6]]), np.array([0, 1, 1, 1]))["balanced"]
    np.testing.assert_allclose(p.mean(0), [0.25, 0.75])
    np.testing.assert_allclose(p.sum(1), 1)


def test_sparse_guard():
    from .sparse_guard import skip

    x = pd.DataFrame(np.zeros((100, 10), bool))
    x.iloc[:70, 0] = True
    assert skip(x, x)
    q = x.copy()
    q.iloc[:30, 1:] = True
    assert not skip(x, q)
    assert not skip(q, q)
    assert skip(q & False, q & False)


def test_marginal_basis():
    from .basis import transform

    x = pd.DataFrame(dict(a=[1.0, 2.0, np.nan, 4.0], b=["x", "y", None, "z"]))
    q = pd.DataFrame(dict(a=[np.nan, 2.0], b=["unseen", "x"]), index=[10, 11])
    a, b = transform(x, q)
    assert b.index.equals(q.index)
    np.testing.assert_allclose(a.mean(), 0, atol=1e-12)
    np.testing.assert_array_equal(b.iloc[0], 0)
    a2, b2 = transform(x, q.iloc[1:])
    pd.testing.assert_frame_equal(a, a2)
    pd.testing.assert_frame_equal(b.iloc[1:], b2)


def test_denoising_design():
    from .mixed_denoise import design

    x = pd.DataFrame(dict(a=np.arange(20.0), b=np.arange(20) % 3), dtype=float)
    x.iloc[2] = np.nan
    z, mask, layout = design(x, [1])
    assert z.shape == (20, 4) and not mask[2].any()
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_array_equal(z[2], 0)
    np.testing.assert_array_equal(layout[1][0], [0, 1, 2])


def test_ordered_encoding():
    from .ordered_peer import encode

    a = pd.DataFrame(dict(g=["a", "b", None], s=[1.0, 2.0, 3.0]))
    b = pd.DataFrame(dict(g=["b", "c", None], s=[3.0, 4.0, 5.0]))
    x, q, c = encode(a, b)
    assert c == ["g"] and x.g.tolist() == [0, 1, -1] and q.g.tolist() == [1, -1, -1]
    assert b.g.iloc[1] == "c"


def test_batch_prior_is_order_invariant():
    from .prior_batch import calibrate

    p = np.tile([[0.4, 0.6], [0.6, 0.4]], (30, 1))
    y = np.arange(80) % 4 == 0
    a, b = calibrate(p, y, False)
    np.testing.assert_allclose(b.mean(0), [0.75, 0.25])
    np.testing.assert_allclose(a.sum(1), 1)
    np.testing.assert_allclose(a[::-1], calibrate(p[::-1], y[::-1], False)[0])
    np.testing.assert_array_equal(p[:1], calibrate(p[:1], y, False)[0])
    np.testing.assert_allclose(calibrate(np.arange(60), np.arange(40), True)[1].mean(), 19.5)


def test_numeric_codebook():
    from .codebook import quantize

    y = np.r_[np.zeros(50), np.arange(100), [2000, 2000, 2000]]
    levels, labels = quantize(y)
    assert len(levels) == 10 and levels[-1] == 2000
    assert np.all(np.diff(levels) > 0)
    np.testing.assert_allclose(levels, [y[labels == i].mean() for i in range(10)])
    np.testing.assert_array_equal(quantize(y[::-1])[1], labels[::-1])
    values = np.array([3.0, 1.0, 1.0, 2.0])
    a, b = quantize(values)
    np.testing.assert_array_equal(a[b], values)


def test_top_class_override():
    from .codebook import override

    p = np.array([[0.2, 0.7, 0.1], [0.0, 1.0, 0.0]])
    q = override(p, np.array([2, 0, 1]), {0: np.array([0.4, 0.6])})
    np.testing.assert_allclose(q, [[0.4, 0.4, 0.2], [0.2, 0.6, 0.2]])
    np.testing.assert_array_equal(override(p, np.arange(3), {}), p)


def test_consensus_permutation():
    from .consensus import combine

    a = np.array([[0.1, 0.9], [0.7, 0.3], [0.0, 1.0]])
    b = np.array([[0.2, 0.8], [0.3, 0.7], [0.3, 0.7]])
    counts = np.array([10, 20])
    expected = combine(a, b, counts, 0.75)
    other = combine(b[::-1, ::-1], a[::-1, ::-1], counts[::-1], 0.25)
    for key, p in expected.items():
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(p, other[key][::-1, ::-1])
    assert expected["shared"][0, 1] > 0.825


def test_risk_bounds_every_label():
    from .risk import protect

    rng = np.random.default_rng(9)
    a, b = rng.dirichlet([0.2, 0.5, 0.8, 1], (2, 1000))
    p = protect(a, b)
    np.testing.assert_allclose(p.sum(1), 1)
    assert (p >= a**1.009 - 1e-14).all()
    np.testing.assert_allclose(protect(a, a), a, atol=1e-14)
    np.testing.assert_allclose(protect(a, b, 0), a, atol=1e-14)
    np.testing.assert_allclose(protect(np.eye(4), b[:4]), np.eye(4))


def test_conditional_gaussian_moments():
    from .conditional_em import posterior, transform

    z = np.array([[2.0, np.nan], [np.nan, -1.0], [np.nan, np.nan], [2.0, 3.0]])
    cov = np.array([[1.0, 0.8], [0.8, 1.0]])
    pred, r = posterior(z, cov)
    np.testing.assert_allclose(pred, [[2.0, 1.6], [-0.8, -1.0], [0.0, 0.0], [2.0, 3.0]])
    np.testing.assert_allclose(r, [[0.0, 0.36], [0.36, 0.0], [1.0, 1.0], [0.0, 0.0]], atol=1e-14)
    _, uncertain = posterior(z, cov, return_cov=True)
    np.testing.assert_allclose(uncertain, cov + np.eye(2) * 0.36)
    train = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) * 3, "c": ["x"] * 100})
    train.loc[1, "b"] = np.nan
    q = train.iloc[:3].copy()
    a, b = transform(train, q)
    assert b.b.notna().all()
    q.iloc[2, 0] = 1e5
    x, y = transform(train, q)
    pd.testing.assert_frame_equal(x, a)
    pd.testing.assert_frame_equal(b.iloc[:2], y.iloc[:2])
    assert y.iloc[2, 0] == 1e5 and y.c.tolist() == ["x"] * 3


def test_transfer_roster():
    from .transfer import roster

    d = roster()
    assert len(d) == 10
    assert len({v["sha256"] for v in d.values()}) == 10
    for t in d.values():
        assert t["target"] not in t["categorical"]
        assert not set(t["exclude"]).intersection(t["categorical"])


def test_gaussian_missing_blocks():
    from .gaussian_peer import design, estimate

    arr = np.column_stack([np.arange(50.0), np.arange(50) % 3])
    arr[2, 1] = np.nan
    arr[5, 0] = np.nan
    z, _ = design(arr, [1])
    assert np.isnan(z[2, 1:]).all()
    result = estimate(Run(), pd.DataFrame(arr), [1], device="cpu")
    assert result[1].shape == (1, 3)
    np.testing.assert_allclose(result[1].sum(1), 1)
    assert 0 <= result[0].item() <= 49


def test_frequency_uses_training_peers_only():
    from .frequency import transform

    train = pd.DataFrame({"x": [1.0] * 60 + list(range(2, 10))})
    q = pd.DataFrame({"x": [2.0, 1.0, np.nan, 99.0]})
    a, b = transform(train, q)
    np.testing.assert_allclose(a.iloc[[0, -1], 1], [np.log(60), 0])
    np.testing.assert_allclose(b.iloc[:, 1], [np.log(2), np.log(61), np.nan, 0])
    aa, bb = transform(train, pd.concat([q] * 5))
    pd.testing.assert_frame_equal(a, aa)
    pd.testing.assert_frame_equal(b, bb.iloc[:4])


def test_replicated_expression_excludes_query_and_handles_zero():
    from .arithmetic import transform

    rng = np.random.default_rng(22)
    x = pd.DataFrame(rng.normal(size=(512, 3)), columns=list("xyz"))
    y = x.x * x.y
    q = x.iloc[:4].copy()
    q.iloc[0, 0] = np.nan
    q.iloc[1, 1] = 0
    a, b = transform(x, q, y, False)
    np.testing.assert_allclose(a.iloc[:, 3], y)
    assert np.isnan(b.iloc[0, 3]) and b.iloc[1, 3] == 0
    alt, _ = transform(x, q * 200, y, False)
    pd.testing.assert_frame_equal(a, alt)
    c, _ = transform(x, q, (y > 0).astype(int), True)
    np.testing.assert_allclose(c.iloc[:, 3], y)


def test_moment_correction_independent_of_other_queries():
    from .moments import classify

    p = np.tile([0.8, 0.2], (80, 1))
    y = np.arange(75) % 2
    _, delta = classify(p, y)
    assert (delta[:, 0] < 0).all()
    np.testing.assert_allclose(delta.sum(1), 0, atol=1e-8)
    p[-1] = [0, 1]
    np.testing.assert_allclose(classify(p, y)[1][:-1], delta[:-1])


def test_long_route_keeps_projection_and_small_contexts():
    from .frozen_peer import long_route

    x = pd.DataFrame(np.ones((8193, 4)))
    y = x[0]
    q = x.iloc[:100].copy()
    assert not long_route(x, q, y, "rmse")
    q.iloc[:5, 1] = np.nan
    assert long_route(x, q, y, "rmse")
    assert not long_route(x.iloc[:-1], q, y.iloc[:-1], "rmse")
    q.iloc[:60, :2] = np.nan
    assert not long_route(x, q, y, "rmse")


def test_repeated_pair_requires_visible_keys():
    from .dependencies import predict

    a, b = np.indices((8, 8)).reshape(2, -1)
    data = np.tile(np.column_stack([a, b, a * 8 + b]), (4, 1)).astype(float)
    x = pd.DataFrame(data)
    x.iloc[:4, 2] = np.nan
    x.iloc[0, 1] = np.nan
    raw = np.nan_to_num(x.to_numpy(), nan=-1)
    result, info = predict(x, [], raw)
    assert info["proposals"] >= 3
    out = result["copy"]
    assert out[0, 2] == -1
    np.testing.assert_array_equal(out[1:4, 2], data[1:4, 2])
    np.testing.assert_array_equal(out[x.notna()], data[x.notna()])


def test_batch_dropout_matched_counts_and_direction():
    from .dropout import views

    rng = np.random.default_rng(4)
    train = pd.DataFrame(rng.random((2000, 4)))
    train.iloc[:10, 0] = np.nan
    query = pd.DataFrame(rng.random((1000, 4)))
    observed = query.mask(rng.random(query.shape) < 0.6 * query)
    a, b, s = views(train, observed)
    assert s > 0.7 and b.isna().iloc[:10, 0].all()
    pd.testing.assert_series_equal(a.isna().sum(), b.isna().sum())
    assert train[b.isna()].mean().mean() > train[a.isna()].mean().mean() + 0.09
    _, _, reverse = views(train, query.mask(rng.random(query.shape) < 0.6 * (1 - query)))
    assert reverse < -0.7


def test_batch_reliability_reversing_estimates():
    from .companion import reliability

    a = np.array([[0.95, 0.05], [0.2, 0.8]])
    prior = np.array([0.5, 0.5])
    for rule in ["per_class", "tempered", "common"]:
        np.testing.assert_allclose(reliability(a, a, prior, rule), a)
        p = reliability(a, a[::-1], prior, rule)
        np.testing.assert_allclose(p.sum(1), 1)
        assert np.all(p > 0)
        assert np.linalg.norm(p - prior) < np.linalg.norm(
            reliability(a, a[::-1], prior, "geometric") - prior
        )


def test_coarse_partition_preserves_conditional_odds():
    from .reconcile import integrate, tilt

    fine = np.array([[0.1, 0.3, 0.6]])
    bins = np.eye(2)[[0, 0, 1]]
    coarse = np.array([[0.7, 0.3]])
    p = tilt(fine, bins, coarse, 1)
    np.testing.assert_allclose(p @ bins, coarse, atol=0.0002)
    np.testing.assert_allclose(p[0, 0] / p[0, 1], 1 / 3)
    samples = np.array([[1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(integrate(samples, [2.5], coarse, 0), 2.5)
    np.testing.assert_allclose(integrate(samples, [2.5], coarse, 1), 2.1, atol=0.0002)


def test_restore_empty_bins_without_using_hidden_values():
    from .reconcile import restore

    samples = np.array([[1.0, 1.0], [3.0, 3.0]])
    coarse = np.array([[0.25, 0.75], [0.5, 0.5]])
    np.testing.assert_allclose(restore(samples, [2.0], coarse, np.array([1.0, 3.0])), [2.5, 2.0])


def test_transport_across_different_bucket_grids():
    from types import SimpleNamespace

    from .reconcile import bucket_means

    dist = SimpleNamespace(borders=np.arange(5.0), log_probs=np.log([[0.1, 0.4, 0.2, 0.3]]))
    output = bucket_means(dist, [0, 4], [2.0], np.array([[0.2, 0.8]]), {"base": 0, "full": 1})
    np.testing.assert_allclose(output["base"], 2.2)
    np.testing.assert_allclose(output["full"], 0.2 * 1.3 + 0.8 * 3.1, atol=0.0002)


def test_second_projection_never_replaces_the_first_or_drops_observed_inputs():
    from .specialist_pool import additional_groups

    train = pd.DataFrame(np.zeros((100, 4), bool))
    missing = train.copy()
    missing.iloc[:42, 0] = True
    missing.iloc[42:75, 1] = True
    groups = additional_groups(train, missing, np.array([0.5, 0.4, 0.05, 0.05]))
    assert len(groups) == 2
    assert not (groups[0][1] & groups[1][1]).any()
    for cols, rows in groups:
        assert missing.iloc[rows, cols].to_numpy().all()


def test_soft_capacity_requires_observed_group_and_respects_permutations():
    from .allocation import allocate, sites

    x = pd.DataFrame({"a": np.tile(np.arange(12.0), 15), "b": np.repeat(np.arange(15), 12)})
    x.loc[0, "a"] = np.nan
    assert set(sites(x, [])) == {0}
    x["b"] = 0
    assert not sites(x, [])
    p = np.array([[0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]])
    g = np.array([0, 0, -1])
    counts = np.array([[1, 0, 0]])
    out = allocate(p, g, counts)
    np.testing.assert_allclose(out.sum(1), 1)
    np.testing.assert_allclose(out[::-1], allocate(p[::-1], g[::-1], counts))
    np.testing.assert_array_equal(out[-1], p[-1])
    assert out[0, 0] < 0.1 and out[0, 2] > 0.25


def test_match_confidence_discounts_irreproducible_training_labels():
    from .record_match import reliability

    ids = np.arange(64)
    target = np.eye(2)[ids % 2]
    weights = np.eye(64)
    assert reliability(target, ids, np.roll(weights, 2, axis=0), False) > 0.95
    assert reliability(target, ids, np.roll(weights, 1, axis=0), False) == 0
    assert reliability(target[:10], ids[:10], weights[:10, :10], False) == 0


def test_weak_evidence_empty_row_and_visible_preservation():
    from .allocation import weak_evidence

    a = np.arange(12, dtype=float)
    x = pd.DataFrame({"v": np.r_[a, np.nan], "c": np.r_[a % 2, np.nan]})
    p = x.fillna(1.0).to_numpy()
    cases = weak_evidence(
        x,
        [1],
        {"split": p},
        {0: a[None, :], 1: np.array([[0.2, 0.8]])},
        {0: np.array([3]), 1: np.array([[0.4, 0.6]])},
    )
    for k, v in cases.items():
        np.testing.assert_array_equal(v[:-1], p[:-1])
        if k != "original":
            np.testing.assert_allclose(v[-1], [5.5, 0])


def test_tail_bins_only_split_supported_levels():
    from .allocation import rare_edges

    z = np.r_[np.zeros(950), np.arange(1.0, 51.0)]
    assert rare_edges(np.arange(500)) is None
    edges = rare_edges(z)
    np.testing.assert_array_equal(rare_edges(z[::-1]), edges)
    assert len(edges) > 0 and np.bincount(np.searchsorted(edges, z)).min() >= 3


def test_record_matching_cost_boundaries():
    from .record_match import path

    x = pd.DataFrame(np.zeros((8192, 4), bool))
    q = x.iloc[:100].copy()
    assert path(x, q, 2) == "reference"
    q.iloc[:10, 0] = True
    assert path(x, q, 2) == "small"
    tall = x.reindex(range(8193), fill_value=False)
    assert path(tall, q, 2) == "long"
    assert path(tall, q, 11) == "reference"
    q.iloc[:60, :2] = True
    assert path(tall, q, 0) == "block"
    assert path(tall.reindex(range(40001), fill_value=False), q, 2) == "reference"
    assert (
        path(
            x.reindex(columns=range(65), fill_value=False),
            q.reindex(columns=range(65), fill_value=False),
            2,
        )
        == "reference"
    )


def test_exclusion_does_not_treat_unknown_levels_as_evidence():
    from .exclusion import adjust, evidence

    train = pd.DataFrame({"key": ["low"] * 100 + ["high"] * 100})
    query = pd.DataFrame({"key": ["high", "absent", None]})
    labels = np.repeat([0, 1], 100)
    score = evidence(train, query, labels)
    np.testing.assert_array_equal(score, [[1, 0], [0, 0], [0, 0]])
    p = adjust(np.full((3, 2), 0.5), score, 0.7)
    assert p[0, 1] > 0.6
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(score[:1], evidence(train, query.iloc[:1], labels))


def test_compact_precision_reproduces_multiarm_estimate():
    from .precision import combine, precise_mean

    a, b, u, v = np.random.default_rng(39).uniform(0, 1, size=(4, 100))
    np.testing.assert_array_equal(precise_mean(a, b, u, v, 1.0), combine(a, b, u, v, 1.0)["precise"])


def test_duel_requires_supported_close_pair():
    from .duel import options

    p = np.array([[0.45, 0.45, 0.10]] * 12 + [[0.1, 0.8, 0.1]] * 10)
    assert not list(options(p, [47, 200, 200]))
    [(i, j, mask)] = options(p, [48, 100, 100])
    assert (i, j) == (0, 1)
    np.testing.assert_array_equal(mask, np.arange(len(p)) < 12)


def test_concurrent_dispatch():
    from .latent_open import selected

    assert selected(["--compact-iqr"]) == "compact_iqr"
    assert selected(["--allocation"]) == "allocation"
    assert selected(["--duel"]) == "duel"
    assert selected(["--reconcile"]) is None


def test_disjoint_dropout_masks_never_restore_or_double_assign():
    from .companion import thin_context
    from .complement import alternate

    rng = np.random.default_rng(800)
    a = pd.DataFrame(rng.normal(size=(1000, 4)))
    a.iloc[:10, 0] = np.nan
    missing = pd.DataFrame(rng.random((500, 4)) < 0.3)
    left, w = thin_context(a, missing)
    right = alternate(a, missing, w)
    for altered in (left, right):
        assert not (a.isna() & altered.notna()).any().any()
        assert (a.notna() & altered.isna()).sum().sum() > 200
    assert not (a.notna() & left.isna() & right.isna()).any().any()


def test_ordinal_mean_and_head_budget():
    from .reconcile import ordinal_mean, thresholds

    levels = np.array([-3.0, 1.0, 12.0])
    p = np.array([[0.2, 0.3, 0.5], [0.4, 0.6, 0.0]])
    np.testing.assert_allclose(ordinal_mean(levels, 1 - p.cumsum(1)[:, :-1]), p @ levels)
    x = pd.DataFrame({i: np.r_[levels.repeat(8), np.nan] for i in range(7)})
    assert not thresholds(x, [])
    assert set(thresholds(x, [0])) == set(range(1, 7))
    x.iloc[0, 1] = np.nan
    assert 1 not in thresholds(x, [0])


def test_leaf_abstains_on_missing_splits_and_unseen_categories():
    from .leaf import correct, honest

    x = pd.DataFrame({"v": ["a", "b"] * 300})
    q = pd.DataFrame({"v": ["a", "b", "c", None]})
    y = x.v.eq("b").astype(int)
    votes = honest(x, q, y)
    np.testing.assert_array_equal(votes, [[3, 0], [0, 3], [0, 0], [0, 0]])
    base = np.full((4, 2), 0.5)
    updated = correct(base, votes, 0.8)
    np.testing.assert_allclose(updated.sum(1), 1.0)
    np.testing.assert_array_equal(updated[2:], base[2:])
    np.testing.assert_array_equal(honest(x, q.iloc[:2], y), votes[:2])


def test_kernel_features_use_training_only_and_center_unseen():
    from .masked_kernel import features

    x = pd.DataFrame({"a": np.arange(20), "b": ["a", "b"] * 10})
    q = pd.DataFrame({"a": [np.nan, 5.0], "b": ["c", "a"]})
    z = features(x, q)
    np.testing.assert_allclose(z[:20].mean(0), 0.0, atol=1e-12)
    assert not z[20].any()
    np.testing.assert_allclose(z[:21], features(x, q.iloc[:1]))


def test_downstream_report_names_match_methods():
    from .latent_down import PEERS, method_name
    from .report import RECORD_CONTROLS

    flags = [False] * 6
    assert method_name(None, *flags) == "latent_down"
    for i, key in enumerate(("disjoint", "evidence", "contrast", "subgroup", "bag", "residual")):
        active = flags.copy()
        active[i] = True
        assert method_name(None, *active) == key + "_down"
    methods = {method_name(k, *flags) for k in PEERS}
    assert len(methods) == len(PEERS)
    assert set(RECORD_CONTROLS) <= methods


def test_dates_require_unambiguous_valid_training_values():
    from .calendar_peer import dates, encode

    a = pd.DataFrame({"text": pd.date_range("2024-01-01", periods=70).strftime("%Y-%m-%d")})
    a.loc[2, "text"] = None
    assert dates(a) == ["text"]
    b = pd.DataFrame({"text": ["2024-02-29", "2024-03-01", "2023-02-29", None, "02/01/2024"]})
    z = encode(b, dates(a))
    assert z.text.iloc[1] - z.text.iloc[0] == 1 and z.text.iloc[2:].isna().all()
    a.loc[0, "text"] = "2023-02-29"
    assert not dates(a)


def test_normalized_risk_downweights_rare_outcomes_and_respects_units():
    from .normalized_risk import shifts

    obs = np.r_[np.zeros(99), 10.0]
    outcomes = np.array([[0.0, 10.0]])
    p = np.array([[0.99, 0.01], [0.9, 0.1]])
    base = np.array([0.1, 1.0])
    delta = shifts(obs, outcomes, p, base)
    transformed = shifts(7 - 3 * obs, 7 - 3 * outcomes, p, 7 - 3 * base)
    assert np.all(delta["joint"] < delta["root"]) and np.all(delta["root"] < 0)
    for k, d in delta.items():
        np.testing.assert_allclose(transformed[k], -3 * d)
    for d in shifts(obs, np.zeros((2, 3)), np.ones((2, 3)), base).values():
        assert not d.any()


def test_risk_caps_leave_short_predictions_intact():
    from .normalized_risk import shifts

    y = np.arange(20.0)
    p = np.ones((14, 20))
    estimates = np.ones(14)
    out = shifts(y, y[None, :], p, estimates, capped=True)
    for k in ("cap16", "cap64", "cap128"):
        np.testing.assert_allclose(out[k], out["root"])


def test_probit_recovers_all_class_intervals_with_ties():
    from .probit import decode, transform

    x = pd.DataFrame({"v": np.tile(np.arange(5), 40)})
    y = pd.Series(np.tile(["z", "a", "b", "b"], 50))
    z, spec = transform(x, y)
    p = decode(z.to_numpy()[:, None], *spec)
    np.testing.assert_array_equal(np.unique(y)[p.argmax(1)], y.to_numpy())
    assert np.isfinite(z).all()


def test_cap64_only_matches_sweep():
    from .normalized_risk import shifts

    rng = np.random.default_rng(2)
    for n in (5, 140):
        args = (
            rng.normal(size=50),
            rng.normal(size=(n, 32)),
            rng.uniform(size=(n, 32)),
            rng.normal(size=n),
        )
        full = shifts(*args, capped=True)
        single = shifts(*args, only64=True)
        assert list(single) == ["cap64"]
        np.testing.assert_array_equal(single["cap64"], full["cap64"])


def test_focused_heads_exclude_target_and_sparse_queries():
    from .probit import request_heads

    x = pd.DataFrame({"response": np.arange(100) % 2, "v": np.arange(100.0)})
    z = x.drop(columns="response")
    jobs = [{"response": (z, x.response)}, {}]
    q = z.copy()
    q.iloc[:40] = np.nan
    requests = [{"response": q}, {}]
    info = request_heads(x, [0], jobs, requests, [0.5])
    key, use, _ = info[0]
    assert use.sum() == 60
    assert list(jobs[1][key][0]) == ["v"]
    assert requests[1][key]["X"].equals(z.iloc[40:])


def test_familiar_mask_guard_distinguishes_concentration_from_shift():
    from .support_guard import concentrated, use_floor

    rows = np.arange(100)[:, None]
    sparse = pd.DataFrame(rows < np.array([40, 35, 3, 4, 2, 1]))
    dense = pd.DataFrame(rows < np.full(6, 30))
    assert concentrated(sparse, sparse)
    assert not concentrated(dense, dense)
    assert not concentrated(sparse, dense)
    y = pd.Series(np.arange(100) % 2)
    x = sparse.astype(float).mask(sparse)
    assert use_floor(x, x, y, "log_loss")
    assert not use_floor(x, x, y, "rmse")


def test_module_votes_require_distinct_support_and_preserve_observed():
    import pytest

    from .modules import discover, refine
    from .repeated import concordance

    pytest.importorskip("torch")
    values = np.repeat(np.arange(40), 4).astype(float)
    x = pd.DataFrame(dict(a=values, b=values**2, c=values + 5, d=values % 2, e=np.arange(len(values))))
    x.loc[::4, "c"] = np.nan
    votes = discover(x, concordance(x, "cpu"))
    assert set(votes) == {2}
    out = refine(x.fillna(0).to_numpy(), votes)
    np.testing.assert_array_equal(out["copy"][:, 2], values + 5)
    np.testing.assert_array_equal(out["copy"][x.notna()], x.to_numpy()[x.notna()])


def test_response_scale_inverse():
    from .response_scale import scales

    y = pd.Series([-10.0, -1.0, -1.0, 0.0, 1.0, 2000.0], index=np.arange(6) + 5)
    for labels, decode in scales(y).values():
        assert labels.index.equals(y.index)
        np.testing.assert_allclose(decode(labels.to_numpy()), y, atol=1e-10)
        values = decode(np.array([[-1e6, 1e6]]))
        np.testing.assert_allclose(values, [[y.min(), y.max()]])


def test_downstream_peer_runtime():
    from pathlib import Path

    from .latent_down import PEERS

    script = Path(__file__).with_name("run.sh").read_text()
    (line,) = [line for line in script.splitlines() if "export COMPANION_DOWN=" in line]
    for flag in PEERS:
        assert f"== {flag} " in line
    assert "set -- fast" in line


def test_tree_marginalization():
    from .marginal_tree import forecast

    y = pd.Series([0, 1, 1, 0] * 24)
    x = pd.DataFrame(dict(a=[0, 0, 1, 1] * 24, b=[0, 1, 0, 1] * 24, c=[0, 0, 1, 1] * 24))
    q = pd.DataFrame(dict(a=[0.0, 0.0, np.nan, 5], b=[0.0, 1.0, np.nan, np.nan], c=[np.nan] * 4))
    result = forecast(x, q, y)
    assert result[0, 0] > 0.7 and result[1, 1] > 0.7
    np.testing.assert_allclose(result[2:], 0.5)
    np.testing.assert_allclose(result.sum(1), 1)
    np.testing.assert_allclose(result[:1], forecast(x, q.iloc[:1], y))


def test_observed_envelope_is_bounded():
    from .envelope import adjust, bounds

    z = np.arange(200, dtype=float)
    x = pd.DataFrame({"a": z, "b": 2 * z + 1, "c": z})
    x.loc[[50, 100], "b"] = np.nan
    lower, upper = bounds(x, [2])
    assert lower[50, 1] < 101 < upper[50, 1] < 110
    assert not np.isfinite(lower[:, 2]).any()
    base = x.fillna(300).to_numpy()
    arms, info = adjust(x, [2], {1: np.full((2, 63), 300.0)}, base)
    assert info["banded"] == 2
    for value in arms.values():
        np.testing.assert_array_equal(value[x.notna()], base[x.notna()])
        assert np.max(abs(value - base)) <= 0.1 * np.nanstd(x.b) + 1e-8
    assert arms["posterior"][50, 1] < 300


def test_replicated_column_screen():
    from .screen_wide import rank_columns, select

    rng = np.random.default_rng(770)
    y = pd.Series(np.resize([False, True], 1600))
    x = pd.DataFrame(rng.normal(size=(len(y), 70)))
    x["shared"] = y.astype("category")
    x["once"] = y.astype(float)
    idx = np.random.default_rng(37).permutation(len(y))
    x.loc[idx[len(y) // 2 :], "once"] = np.nan
    w = rank_columns(x, y)
    assert w[-1] == 0
    assert w[-2] > 0
    assert select(x, y, 1).tolist() == ["shared"]
    assert len(select(x, y)) == 48


def test_wide_screen_excludes_binary_and_block_inputs():
    from .screen_extension import eligible

    rng = np.random.default_rng(42)
    y = pd.Series(np.arange(200) % 2)
    z = pd.DataFrame(rng.normal(size=(200, 100)))
    a = z.mask(rng.random(z.shape) < 0.1)
    b = z.mask(rng.random(z.shape) < 0.1)
    assert eligible(a, b, y, "roc_auc")
    assert not eligible(a, b, y, "rmse")
    assert not eligible(a.gt(0).astype(float).mask(a.isna()), b, y, "roc_auc")
    b.iloc[:150, :50] = np.nan
    assert not eligible(a, b, y, "roc_auc")


def test_wide_deployment_uses_same_fixed_blend(monkeypatch):
    from . import screen_extension, screen_wide, specialist, support_guard

    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(200, 80))).mask(rng.random((200, 80)) < 0.1)
    y = pd.Series(np.arange(len(x)) % 2)
    base = np.array([[0.9999, 0.0001], [0.6, 0.4]])
    monkeypatch.setattr(specialist, "predict", lambda *a, **kw: (base, 0))
    monkeypatch.setattr(screen_wide, "peer", lambda *a: np.array([[0.1, 0.9], [0.2, 0.8]]))
    monkeypatch.setattr(support_guard, "predict", lambda *a: (base, dict(path="fallback")))
    out, info = screen_extension.predict(None, x, x, y, "roc_auc", None)
    assert info["path"] == "wide"
    np.testing.assert_allclose(out, [[0.9999, 0.0001], [0.5, 0.5]])
    assert screen_extension.predict(None, x, x, y, "rmse", None)[1]["path"] == "fallback"


def test_calibration_preserves_context_classes():
    from .readout import adjust, partition

    y = np.r_[np.arange(100) % 3, 3]
    context, held = partition(y)
    np.testing.assert_array_equal(np.unique(y[context]), np.arange(4))
    assert not np.intersect1d(context, held).size
    np.testing.assert_array_equal(np.union1d(context, held), np.arange(len(y)))
    p = np.array([[0.4, 0.6], [0.2, 0.8]])
    np.testing.assert_allclose(adjust(p, np.zeros_like(p), 0.5), p)


def test_calibration_does_not_use_other_query_rows():
    import pytest

    from .readout import correct

    torch = pytest.importorskip("torch")
    x = torch.arange(96, dtype=torch.float32).reshape(3, 8, 4)
    p = np.full((8, 2), 0.5)
    y = np.arange(6) % 2
    d = correct(x, p, y)
    x[:, -1] *= -1
    p[-1] = [0.3, 0.7]
    np.testing.assert_allclose(correct(x, p, y)[0], d[0], atol=1e-6)


def test_pairwise_differences_depend_on_context_only():
    from .large_boost import enrich

    z = np.linspace(-1, 1, 512)
    a = pd.DataFrame(dict(x=z, y=z * 2, z=z + 1))
    b = a.iloc[:4].copy()
    b.loc[0, "x"] = np.nan
    train, test = enrich(a, b)
    assert train.shape[1] == 6
    assert test.iloc[0, 3:].isna().sum() == 2
    second, _ = enrich(a, b * 1000)
    pd.testing.assert_frame_equal(train, second)
    none = a.iloc[:, :2]
    assert enrich(none, b.iloc[:, :2])[0] is none


def test_large_contrast_route_is_bounded(monkeypatch):
    from . import differences

    x = pd.DataFrame(np.random.default_rng(99).normal(size=(40001, 4)))
    x.iloc[::5] = np.nan
    q = x.iloc[:500].copy()
    assert not differences.eligible(x, q, "log_loss")
    monkeypatch.setattr(differences, "enrich", lambda a, b: (a.copy(), b))
    assert differences.eligible(x, q, "log_loss")
    assert not differences.eligible(x, q, "rmse")
    assert not differences.eligible(x, q.fillna(0), "log_loss")
    assert not differences.eligible(x.iloc[:40000], q, "log_loss")


def test_interval_completion_uses_visible_counts_only():
    from .bands import balance, margins

    counts = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    groups = np.array([0, 1])
    out = margins(groups, counts, 6)
    np.testing.assert_allclose(out.sum(1), 1)
    assert out[0, 1] > 0.99 and out[1, 2] > 0.99
    assert margins(groups, counts * 2, 12) is None
    p = balance(np.array([[0.9, 0.1], [0.4, 0.6]]), np.array([0.5, 1.5]))
    np.testing.assert_allclose(p.sum(0), [0.5, 1.5])
    np.testing.assert_allclose(p.sum(1), 1)


def test_partition_signal_requires_stable_halves():
    from .partition_peer import split

    rng = np.random.default_rng(84)
    x = pd.DataFrame({"a": rng.normal(size=900), "b": rng.choice(["v", "w"], size=900)})
    y = (x.a > 0).astype(int)
    rule = split(x, y, False)
    assert rule[1] == "a" and rule[0] > 0.9
    assert split(x, x.b, False)[1] == "b"
    assert split(x, y * 0, True) is None
    assert split(x.iloc[:100], y.iloc[:100], True) is None


def test_partition_imputation_drops_response_and_preserves_visible(monkeypatch):
    from . import partition_peer

    x = pd.DataFrame({"a": np.arange(1000.0), "b": np.repeat([0.0, 1.0], 500)})
    x.loc[::5, "b"] = np.nan
    p = {1: np.tile([0.6, 0.4], (200, 1))}
    base = x.fillna(0).to_numpy()

    def fake(run, a, q, y, metric, prob, rule):
        assert list(a) == list(q) == ["a"]
        assert not a.index.intersection(q.index).size
        return prob[:, ::-1], len(q)

    monkeypatch.setattr(partition_peer, "predict_halves", fake)
    arms, count = partition_peer.reconstruct(None, x, [1], base, p, p)
    assert count == 200
    for v in arms.values():
        np.testing.assert_array_equal(v[x.notna()], base[x.notna()])


def test_joint_lift_observed_support_and_query_independence():
    from .joint_lift import transform

    a = pd.DataFrame({"x": np.arange(1000) % 2, "y": np.arange(1000) % 2})
    b = pd.DataFrame({"x": [0.0, 1.0, None, 0.0], "y": [0.0, 0.0, 0.0, 2.0]})
    u, v = transform(a, b)
    assert v.iloc[0, -1] > 0 > v.iloc[1, -1]
    assert v.iloc[2:, -1].isna().all()
    assert v.iloc[0, -1] == u.iloc[0, -1]
    train, query = transform(a, b.iloc[:1])
    pd.testing.assert_frame_equal(train, u)
    pd.testing.assert_frame_equal(query, v.iloc[:1])
    assert transform(a.iloc[:10], b)[0].shape[1] == 2


def test_selection_moments_account_for_redundant_visible_feature():
    from .selection_bias import adjust, correction

    x = pd.DataFrame({"a": np.arange(1200.0), "b": np.arange(1200.0)})
    q = x.copy()
    q.loc[800:, "a"] = np.nan
    q.loc[900:, "b"] = np.nan
    y = x.a.copy()
    raw, cond, slope = correction(x, q, y, True)
    assert slope > 0 and 0 < cond[850, 0] < raw[850, 0]
    assert not cond[:800].any()
    np.testing.assert_allclose(cond[901:], raw[901:])
    assert not correction(x, x, y, True)[1].any()
    cls = y.gt(500).astype(int)
    delta = correction(x, q, cls, False)[1]
    p = adjust(np.full((len(x), 2), 0.5), delta, cls, False)
    np.testing.assert_allclose(p.sum(1), 1)
    assert p[-1, 1] > 0.5


def test_batch_correction_skips_wide_and_familiar_masks():
    from .selection_bias import eligible

    x = pd.DataFrame(np.ones((500, 8)))
    y = x[0]
    assert not eligible(x, x, y, "rmse")
    q = x.mask(np.random.default_rng(115).random(x.shape) < 0.3)
    assert eligible(x, q, y, "rmse")
    assert not eligible(q, q, y, "rmse")
    wide = pd.DataFrame(np.ones((500, 65)))
    assert not eligible(wide, wide, y, "rmse")
