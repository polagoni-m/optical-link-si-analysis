import numpy as np
import pytest

from olsi.prbs import pam4_levels, pam4_symbols, prbs


def _max_run(bits, value):
    best = run = 0
    for b in bits:
        run = run + 1 if b == value else 0
        best = max(best, run)
    return best


@pytest.mark.parametrize("k", [7, 9, 11, 15])
def test_period_and_balance(k):
    p = (1 << k) - 1
    s = prbs(k, 3 * p)
    assert np.array_equal(s[:p], s[p : 2 * p])
    assert np.array_equal(s[:p], s[2 * p : 3 * p])
    one = s[:p]
    assert one.sum() == 1 << (k - 1)  # 2^(k-1) ones, 2^(k-1)-1 zeros
    # maximal length: no shorter period among the divisors of 2^k - 1
    for d in range(1, p):
        if p % d == 0:
            assert not np.array_equal(one, np.roll(one, d))
    # longest run of ones is k, of zeros k-1
    ext = np.r_[one, one]
    assert _max_run(ext, 1) == k
    assert _max_run(ext, 0) == k - 1


def test_prbs31_window_statistics():
    s = prbs(31, 1 << 20)
    assert abs(s.mean() - 0.5) < 1e-2  # a window, not a full period
    # recursion x^31 + x^28 + 1 holds everywhere in the window
    assert np.array_equal(s[31:], s[3:-28] ^ s[:-31])


def test_seed_changes_phase_not_sequence():
    a = prbs(7, 254)
    b = prbs(7, 127, seed=0b1010101)
    # b must be a cyclic shift of a
    assert any(np.array_equal(b, a[i : i + 127]) for i in range(127))


def test_pam4_gray_mapping():
    bits = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    sym = pam4_symbols(bits)
    assert sym.tolist() == [0, 1, 2, 3]
    assert np.allclose(pam4_levels(sym), [0, 1 / 3, 2 / 3, 1])
    # adjacent levels differ by exactly one bit (Gray)
    inv = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
    for m in range(3):
        assert sum(x != y for x, y in zip(inv[m], inv[m + 1], strict=True)) == 1
