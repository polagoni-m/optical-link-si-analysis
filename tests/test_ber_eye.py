import numpy as np
import pytest
from scipy import special

from olsi import eye


def test_q_ber_erfc_relation():
    assert eye.q_to_ber(7.034) == pytest.approx(1.0e-12, rel=2e-3)
    assert eye.q_to_ber(6.0) == pytest.approx(0.5 * special.erfc(6 / np.sqrt(2)))
    for b in [1e-3, 1e-9, 1e-15]:
        assert eye.q_to_ber(eye.ber_to_q(b)) == pytest.approx(b, rel=1e-9)


def test_stat_ber_no_isi_matches_closed_form():
    bits = np.array([0, 1] * 50)
    s = bits.astype(float)  # levels 0 and 1, no ISI
    sigma = 0.1
    ber = eye.stat_ber_nrz(s, bits, sigma, sigma, [0.5])[0]
    assert ber == pytest.approx(eye.q_to_ber(0.5 / sigma), rel=1e-9)


def test_bathtub_finds_optimum_threshold_unequal_noise():
    bits = np.array([0, 1] * 50)
    s = bits.astype(float)
    sig0, sig1 = 0.05, 0.15
    ber, th = eye.bathtub_nrz(s[None, :], bits, sig0, sig1, n_th=401)
    # optimum threshold for unequal sigmas is close to mu0 + sig0 * D/(sig0+sig1)
    assert th[0] == pytest.approx(0.25, abs=0.02)
    q = 1.0 / (sig0 + sig1)
    # the true optimum is slightly better than the equal-Q threshold
    assert 0.8 * eye.q_to_ber(q) <= ber[0] <= eye.q_to_ber(q)


def test_error_counting_matches_statistics():
    rng = np.random.default_rng(3)
    n = 400_000
    bits = rng.integers(0, 2, n).astype(np.uint8)
    sigma = 0.5 / 3.2  # Q = 3.2 -> BER ~ 6.9e-4
    noisy = bits + sigma * rng.standard_normal(n)
    k = eye.count_errors(noisy, bits, 0.5)
    lo, hi = eye.clopper_pearson(k, n, 0.999)
    assert lo <= eye.q_to_ber(3.2) <= hi


def test_eye_width_interpolation():
    phases = np.linspace(-0.5, 0.5, 33)
    bathtub = 10 ** (-12 + 40 * (np.abs(phases) - 0.2))  # 1e-12 at |x|=0.2 UI
    bathtub = np.minimum(bathtub, 0.5)
    w = eye.eye_width_from_bathtub(bathtub, 1e-12, phases[1] - phases[0])
    assert w == pytest.approx(0.4, abs=1e-6)


def test_pam4_ser_no_isi():
    sym = np.tile(np.arange(4), 25)
    s = sym / 3.0
    sigma = 0.04
    ser = eye.stat_ser_pam(s, sym, [sigma] * 4)
    # inner symbols have two error directions, outer ones one: 1.5 * 2Q/4... avg
    q = eye.q_to_ber((1 / 6) / sigma)
    assert ser == pytest.approx(q * (1 + 2 + 2 + 1) / 4, rel=1e-9)
