import numpy as np
import pytest

from olsi import filters as flt


@pytest.mark.parametrize("fc", [1e8, 833e6, 1.4e9])
def test_single_pole_f3db(fc):
    assert flt.f3db_numeric(flt.single_pole(fc), fc / 1e3, fc * 100) == pytest.approx(fc, rel=1e-6)


def test_two_pole_cascade_f3db_closed_form():
    a, b = 833e6, 1.4e9
    # |H|^2 = 1/((1+x^2/a^2)(1+x^2/b^2)) = 1/2  ->  quadratic in x^2
    A = 1 / (a * a * b * b)
    B = 1 / a**2 + 1 / b**2
    x2 = (-B + np.sqrt(B * B + 4 * A)) / (2 * A)
    h = flt.cascade(flt.single_pole(a), flt.single_pole(b))
    assert flt.f3db_numeric(h, 1e5, 1e11) == pytest.approx(np.sqrt(x2), rel=1e-6)


def test_identical_poles_bandwidth_shrink():
    fc = 1e9
    h = flt.cascade(flt.single_pole(fc), flt.single_pole(fc))
    assert flt.f3db_numeric(h, 1e5, 1e11) == pytest.approx(fc * np.sqrt(np.sqrt(2) - 1), rel=1e-6)


@pytest.mark.parametrize("order", [2, 4])
def test_bessel_normalised_to_f3db(order):
    h = flt.bessel_thomson(5e9, order)
    assert abs(h(np.array([5e9]))[0]) == pytest.approx(1 / np.sqrt(2), rel=1e-6)
    assert abs(h(np.array([1.0]))[0]) == pytest.approx(1.0, rel=1e-9)


def test_single_pole_noise_bandwidth_is_pi_over_2_fc():
    fc = 1e9
    nbw = flt.noise_bandwidth(flt.single_pole(fc), 2000 * fc, n=2_000_001)
    # truncated integral: fc * atan(2000)
    assert nbw == pytest.approx(fc * np.arctan(2000.0), rel=1e-4)
    assert nbw == pytest.approx(np.pi / 2 * fc, rel=1e-3)


def test_single_pole_rise_time():
    fc, fs, n = 1e9, 1e12, 1 << 16
    step = np.zeros(n)
    step[n // 4 :] = 1.0
    y = flt.apply_freq_response(step, fs, flt.single_pole(fc))
    tr = flt.rise_time_10_90(y[n // 4 - 10 : n // 2], 1 / fs)
    assert tr == pytest.approx(np.log(9) / (2 * np.pi * fc), rel=2e-3)


def test_parseval_and_unity_dc_impulse():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4096)
    X = np.fft.fft(x)
    assert np.sum(x**2) == pytest.approx(np.sum(np.abs(X) ** 2) / len(x), rel=1e-12)
    h = flt.impulse_response(flt.single_pole(1e9), 64e9, 1 << 14)
    assert h.sum() == pytest.approx(1.0, rel=1e-9)


def test_filtering_preserves_energy_for_allpass_delay():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(1024)
    y = flt.apply_freq_response(x, 1.0, lambda f: np.exp(-2j * np.pi * f * 3.0))
    assert np.allclose(y, np.roll(x, 3), atol=1e-9)
