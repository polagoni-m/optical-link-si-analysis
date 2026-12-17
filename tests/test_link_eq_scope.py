import numpy as np
import pytest

from olsi import equalize as eqz
from olsi import filters as flt
from olsi.link import LinkConfig
from olsi.params import (
    LED_A,
    RECEIVER,
    dbm_to_w,
    fit_power_law,
    input_noise_current_density,
    led_f3db_hz,
    tau_from_f3db,
)
from olsi.prbs import prbs
from olsi.scope import Scope


def test_reported_lifetimes_consistent_with_single_pole():
    # [F16]: 833 MHz <-> 0.19 ns, 397 MHz <-> 0.40 ns
    assert tau_from_f3db(833e6) == pytest.approx(0.19e-9, abs=0.005e-9)
    assert tau_from_f3db(397e6) == pytest.approx(0.40e-9, abs=0.005e-9)


def test_led_interpolation_and_range():
    assert led_f3db_hz(LED_A, LED_A["J_kA_cm2"][-1]) == pytest.approx(833e6)
    with pytest.raises(ValueError):
        led_f3db_hz(LED_A, 30.0)


def test_power_law_fit_exact():
    J = np.array([1.0, 2.0, 4.0, 8.0])
    a, b = fit_power_law(J, 3.0 * J**0.5)
    assert (a, b) == pytest.approx((3.0, 0.5))


def test_receiver_noise_vs_datasheet_output_noise():
    # i_n * G * sqrt(NBW) of the single-pole model vs the 2.5 mV rms spec
    nbw = np.pi / 2 * RECEIVER["f_high_hz"]
    v = input_noise_current_density() * RECEIVER["transimpedance_V_per_A"] * np.sqrt(nbw)
    assert 1.5e-3 < v < 3.5e-3


def test_simulated_noise_matches_analytic_sigma():
    cfg = LinkConfig(led_f3db_hz=800e6, p_avg_w=dbm_to_w(-6))
    bits = prbs(7)
    sps, baud = 16, 1e9
    out = cfg.simulate(np.tile(bits, 40), baud, sps, np.random.default_rng(5))
    noise = out["v"] - out["v_clean"]
    sig0, sig1 = cfg.sigma_levels(2)  # full analogue noise bandwidth
    # average of the two level-dependent variances (balanced pattern)
    expected = np.sqrt(0.5 * (sig0**2 + sig1**2))
    assert noise.std() == pytest.approx(expected, rel=0.03)


def test_pulse_response_area():
    cfg = LinkConfig(led_f3db_hz=800e6, p_avg_w=1e-3)
    sps = 16
    p = cfg.pulse_response(1e9, sps)
    v0, v1 = cfg.voltage_levels()
    assert p.sum() / sps == pytest.approx(v1 - v0, rel=1e-6)


def test_ffe_equalises_known_isi():
    rng = np.random.default_rng(0)
    x = rng.choice([-1.0, 1.0], 5000)
    y = x + 0.5 * np.roll(x, 1)  # one post-cursor
    w = eqz.ffe_fit(y, x, n_taps=9, n_pre=2)
    z = eqz.ffe_apply_symbols(y, w, 2)
    assert np.sqrt(np.mean((z - x) ** 2)) < 0.01
    # zero-forcing inverse 1/(1+0.5 D) = 1 - 0.5 D + 0.25 D^2 ...
    assert w[2:5] == pytest.approx([1.0, -0.5, 0.25], abs=0.01)


def test_noise_gain_white():
    w = np.array([0.1, 1.0, -0.4])
    assert eqz.noise_gain(w, np.r_[1.0, 0.0, 0.0]) == pytest.approx(np.linalg.norm(w))


def test_ideal_scope_is_transparent():
    rng = np.random.default_rng(1)
    fs = 128e9
    x = flt.apply_freq_response(rng.standard_normal(1 << 14), fs, flt.bessel_thomson(4e9, 4))
    sc = Scope(bw_hz=30e9, fs_hz=64e9)
    y = sc.acquire(x, fs, rng)
    ref = flt.apply_freq_response(x, fs, flt.bessel_thomson(30e9, 4))  # front end only
    err = np.sqrt(np.mean((y - ref) ** 2)) / x.std()
    assert err < 0.01


def test_scope_adc_noise_rms():
    sc = Scope(bw_hz=10e9, fs_hz=40e9, enob=6, full_scale_v=1.0)
    assert sc.adc_sigma() == pytest.approx(1 / (64 * np.sqrt(12)))


def test_statistical_sigma_uses_full_receiver_noise_bandwidth():
    # the BER noise must not depend on the simulation sample rate
    from olsi.analysis import _sigmas

    cfg = LinkConfig(led_f3db_hz=800e6, p_avg_w=dbm_to_w(-6))
    s_lo = _sigmas(cfg, fs=16 * 1e9)
    s_hi = _sigmas(cfg, fs=64 * 10e9)
    assert s_lo == pytest.approx(s_hi)
    nbw = np.pi / 2 * RECEIVER["f_high_hz"]
    tia = input_noise_current_density() * RECEIVER["transimpedance_V_per_A"] * np.sqrt(nbw)
    assert s_lo[0] > tia  # TIA noise plus shot noise, over the full band


def test_best_phase_tie_break_when_ber_underflows():
    # high power, fast LED: BER underflows to 0 at many phases; the chosen
    # phase must be the widest-open one (the pulse peak), not the first zero
    from olsi import analysis as an

    cfg = LinkConfig(led_f3db_hz=833e6, p_avg_w=dbm_to_w(0))
    r = an.analyze_nrz(cfg, 1.0e9, None, 16)
    assert r["ber"] == 0.0
    eh = [
        an.eye.eye_height_nrz(r["samples"][p], prbs(7), r["sigma0"], r["sigma1"], 7.034)
        for p in range(16)
    ]
    assert r["best_phase_index"] == int(np.argmax(eh))
