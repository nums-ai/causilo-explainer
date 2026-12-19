import numpy as np
import pytest

from benchmarks.causal import scm


@pytest.mark.parametrize("mechanism", scm.MECHANISMS)
@pytest.mark.parametrize("seed", [0, 1])
def test_nested_replay_and_direction(mechanism, seed):
    small = scm.sample(mechanism, seed, 8)
    large = scm.sample(mechanism, seed, 32)
    for a, b in zip(small, large, strict=True):
        np.testing.assert_allclose(a, b[:8])
    assert scm.truth(seed) == (1 if seed == 0 else -1)
    assert not np.array_equal(*small)


def test_linear_shift_equations():
    def target(shift):
        return scm.environments("linear_nongaussian", shift, 1, 32)[1][0].T

    y, x = target("none")
    noisy, same_x = target("noise")
    changed, same_x2 = target("function")
    np.testing.assert_array_equal(x, same_x)
    np.testing.assert_array_equal(x, same_x2)
    signal = 2 * y - noisy
    gain = signal / x
    np.testing.assert_allclose(gain, gain[0])
    np.testing.assert_allclose(changed - y, gain * 1.5 * np.tanh(x))
    for shift in ("mean", "variance", "distribution"):
        shifted_y, shifted_x = target(shift)
        np.testing.assert_allclose(shifted_y - y, gain * (shifted_x - x))


def test_invalid_protocol():
    with pytest.raises(ValueError):
        scm.sample("unknown", 1, 32)
    with pytest.raises(ValueError):
        scm.environments("sine", "unknown", 1, 32)
    with pytest.raises(ValueError):
        scm.sample("sine", 1, 0)
