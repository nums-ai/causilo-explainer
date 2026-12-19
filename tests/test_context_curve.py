import numpy as np
import pytest

from benchmarks.causal import track_b as b


def test_fixed_budget_and_swapping():
    rng = np.random.default_rng(88)
    env = [(rng.normal(size=(16, 2)), rng.normal(size=(16, 2))) for _ in range(2)]
    calls = []

    def predict(x, y, q):
        assert len(x) == len(y) == len(q) == 16
        assert not np.intersect1d(x, q).size
        calls.append(np.column_stack((x, y)))
        return np.full(16, y.mean())

    first = b._curves(env, predict)
    assert len(calls) == 16
    for i, k in enumerate((0, 4, 8, 16)):
        np.testing.assert_array_equal(calls[i], np.vstack((env[0][0][:k], env[1][0][k:])))
    second = b._curves([(a[:, ::-1], v[:, ::-1]) for a, v in env], predict)
    for key in ("area", "gap", "recovery"):
        assert b._scores(first, key)["all"] == pytest.approx(-b._scores(second, key)["all"])
    with pytest.raises(ValueError):
        b._curves(env, lambda x, y, q: np.zeros((len(x), 1)))


def test_recovery_requires_sustained_improvement():
    result = b._summarize([0, 4, 8, 16], [2.0, 1.0, 1.5, 1.0])
    assert result["recovery"] == 16
    assert result["area"] == pytest.approx(5 / 16)
    assert result["gap"] == 1


def test_mss_receives_both_splits_and_environments():
    env = [(np.zeros((4, 2)) + i, np.ones((4, 2)) + i) for i in (0, 2)]

    def check(x, label, z=None):
        np.testing.assert_array_equal(x[:, 0], np.repeat(np.arange(4), 4))
        np.testing.assert_array_equal(label[:, 0], np.repeat([0, 1], 8))
        return 0.03 if z is None else 0.01

    np.testing.assert_allclose(b._baseline(env, check), [[0.03, 0.01]] * 2)


def test_batch_and_sequential_curves_match():
    class Constant:
        def __call__(self, x, y, q):
            return np.full_like(q, y.mean())

        def infer(self, tables, quantiles, batch):
            assert batch and not quantiles
            return [self(*t) for t in tables]

    env = b.environments("sine", "mean", 100, 128)
    assert b._curves(env, Constant()) == b._curves(env, Constant(), 4)


def test_cpu_grid_orders_seed_and_budget(monkeypatch):
    def inspect(env, meta):
        assert meta["seed"] == 0
        assert meta["n"] == 128
        assert all(split.shape == (128, 2) for pair in env for split in pair)
        yield meta

    monkeypatch.setattr(b, "_mss", inspect)
    assert len(b._cpu_case(("sine", "mean", 128, 0))) == 1


def test_environment_gain_uses_held_out_rows():
    from benchmarks.causal.hybrid import environment_gain

    z = np.tile(np.arange(8.0), (16, 1)).reshape(-1, 1)
    a = np.column_stack((z, z))
    shifted = a + [100.0, 0.0]
    env = ((a, a), (shifted, shifted))
    assert environment_gain(env, 1) == pytest.approx(0.0)
    assert environment_gain(env, 0) > 0.5
    assert environment_gain(env[::-1], 0) == pytest.approx(environment_gain(env, 0))
    assert environment_gain(((a, shifted), (shifted, a)), 0) < 0.0
