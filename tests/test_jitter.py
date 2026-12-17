import numpy as np
import pytest

from olsi import jitter


@pytest.mark.parametrize("dj,rj", [(20e-12, 2e-12), (10e-12, 3e-12), (40e-12, 1e-12)])
def test_dual_dirac_recovers_known_rj_dj(dj, rj):
    rng = np.random.default_rng(7)
    t = jitter.synth_dual_dirac(2_000_000, dj, rj, rng)
    fit = jitter.dual_dirac_fit(t, p_lo=1e-5, p_hi=1e-2)
    assert fit["rj"] == pytest.approx(rj, rel=0.05)
    assert fit["dj_dd"] == pytest.approx(dj, abs=0.1 * rj + 0.02 * dj)


def test_total_jitter_formula():
    # Q(1e-12) with transition density 0.5 is 7.034
    tj = jitter.total_jitter(10e-12, 1e-12, 1e-12)
    assert tj == pytest.approx(10e-12 + 2 * 7.034e-12, rel=1e-3)


def test_crossings_of_sine_and_zero_tie():
    fs, f0 = 1e12, 1e9
    t = np.arange(20000) / fs
    v = np.sin(2 * np.pi * f0 * t + 0.3)
    c = jitter.crossing_times(v, 0.0, 1 / fs)
    # zero crossings every half period -> clean "1010" clock, UI = 0.5 ns
    assert np.allclose(np.diff(c), 0.5e-9, atol=1e-15)
    assert np.max(np.abs(jitter.tie(c, 0.5e-9))) < 1e-15


def test_rj_from_noise_matches_sigma_over_slope():
    # additive noise sigma_v on an edge of slope S gives timing sigma sigma_v/S
    rng = np.random.default_rng(11)
    fs, ui = 1e12, 1e-9
    n_ui = 4000
    t = np.arange(n_ui * 1000) / fs
    v = np.sin(np.pi * t / ui)  # crossings every UI, slope pi/ui at crossings
    sig_v = 0.01
    # smooth noise: sample-held per crossing neighbourhood (white noise would
    # cause multiple crossings); use low-pass noise much slower than the edge
    from olsi.filters import apply_freq_response, single_pole

    nz = apply_freq_response(rng.standard_normal(len(v)), fs, single_pole(2e9))
    nz *= sig_v / nz.std()
    c = jitter.crossing_times(v + nz, 0.0, 1 / fs)
    sig_t = jitter.tie(c, ui).std()
    assert sig_t == pytest.approx(sig_v / (np.pi / ui), rel=0.1)
