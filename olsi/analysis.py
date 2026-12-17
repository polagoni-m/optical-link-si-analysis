"""Higher-level analyses built on the link model: eye/BER evaluation with and
without equalisation, max-rate search, sensitivity, and jitter extraction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import optimize

from . import equalize as eqz
from . import eye
from . import filters as flt
from . import jitter as jit
from .link import LinkConfig
from .prbs import pam4_levels, pam4_symbols, prbs

HD_FEC = 3.8e-3  # pre-FEC BER threshold used by [F16] for PAM/OFDM


def _sigmas(cfg: LinkConfig, fs: float, n_levels: int = 2) -> np.ndarray:
    # Full analogue noise bandwidth of the receiver, independent of the
    # simulation sample rate ``fs`` (kept in the signature for callers).
    return cfg.sigma_levels(n_levels)


def analyze_nrz(
    cfg: LinkConfig,
    baud: float,
    bits: np.ndarray | None = None,
    sps: int = 32,
    ber_target: float = 1e-12,
) -> dict:
    """Statistical NRZ analysis of one periodic pattern (default PRBS7)."""
    bits = prbs(7) if bits is None else bits
    sim = cfg.simulate(bits.astype(float), baud, sps, noise=False)
    v = sim["v_clean"]
    pulse = cfg.pulse_response(baud, sps, n_ui=max(64, len(bits)))
    ref = eye.cursor_index(pulse) % len(v)
    S = eye.phase_samples(v, sps, len(bits), ref)
    sig0, sig1 = _sigmas(cfg, sim["fs"])
    tub, th = eye.bathtub_nrz(S, bits, sig0, sig1)
    q_t = eye.ber_to_q(ber_target)
    # Best phase = lowest BER. Where the Gaussian tail underflows to the same
    # value (e.g. 0.0) at several phases, break the tie by the largest eye
    # height at the target BER instead of taking the first phase.
    eh = np.array([eye.eye_height_nrz(S[p], bits, sig0, sig1, q_t) for p in range(sps)])
    ib = int(np.lexsort((-eh, tub))[0])
    return {
        "ber": float(tub[ib]),
        "best_phase_ui": (ib - sps // 2) / sps,
        "best_phase_index": ib,
        "threshold": float(th[ib]),
        "bathtub": tub,
        "eye_height_isi": eye.eye_height_nrz(S[ib], bits, 0, 0, 0.0),
        "eye_height_at_target": eye.eye_height_nrz(S[ib], bits, sig0, sig1, q_t),
        "eye_width_at_target_ui": eye.eye_width_from_bathtub(tub, ber_target, 1 / sps),
        "sigma0": sig0,
        "sigma1": sig1,
        "ref": ref,
        "v": v,
        "samples": S,
    }


def analyze_nrz_ffe(
    cfg: LinkConfig,
    baud: float,
    bits: np.ndarray | None = None,
    sps: int = 32,
    n_taps: int = 7,
    n_pre: int = 1,
    ber_target: float = 1e-12,
    phase_step: int = 2,
) -> dict:
    """NRZ with a T-spaced MMSE FFE; taps re-fitted at every candidate phase."""
    bits = prbs(7) if bits is None else bits
    base = analyze_nrz(cfg, baud, bits, sps, ber_target)
    S = base["samples"]
    sig0, sig1 = base["sigma0"], base["sigma1"]
    ui = 1 / baud
    acf = eqz.noise_acf_ui(cfg.h_noise(), ui, n_taps, baud * sps / 2, n_f=50_001)
    v0, v1 = cfg.voltage_levels()
    target = bits * (v1 - v0)
    noise_var = 0.5 * (sig0**2 + sig1**2)
    best = None
    for p in range(0, sps, phase_step):
        w = eqz.ffe_fit(S[p], target, n_taps, n_pre, noise_var, acf)
        g = eqz.noise_gain(w, acf)
        z = eqz.ffe_apply_symbols(S[p], w, n_pre)
        tub, th = eye.bathtub_nrz(z[None, :], bits, g * sig0, g * sig1)
        if best is None or tub[0] < best["ber"]:
            best = {"ber": float(tub[0]), "phase": p, "w": w, "gain": g, "th": float(th[0])}
    # full bathtub with the chosen taps applied to the oversampled waveform
    vz = eqz.ffe_apply_waveform(base["v"], best["w"], n_pre, sps)
    Sz = eye.phase_samples(vz, sps, len(bits), base["ref"])
    g = best["gain"]
    tub, _ = eye.bathtub_nrz(Sz, bits, g * sig0, g * sig1)
    ib = best["phase"]
    q_t = eye.ber_to_q(ber_target)
    return {
        "ber": best["ber"],
        "taps": best["w"].tolist(),
        "noise_gain": g,
        "bathtub": tub,
        "eye_height_isi": eye.eye_height_nrz(Sz[ib], bits, 0, 0, 0.0),
        "eye_height_at_target": eye.eye_height_nrz(Sz[ib], bits, g * sig0, g * sig1, q_t),
        "eye_width_at_target_ui": eye.eye_width_from_bathtub(tub, ber_target, 1 / sps),
        "v": vz,
        "ref": base["ref"],
        "n_pre": n_pre,
    }


def best_ctle(
    cfg: LinkConfig, baud: float, bits=None, sps: int = 32, ratios=(1.5, 2.0, 3.0, 4.0, 6.0)
) -> tuple[dict, dict]:
    """Zero placed on the LED pole; pick the pole ratio with the lowest BER.

    fp2 is fixed at max(baud, 2*fp1) so the CTLE does not add excess noise
    bandwidth far above Nyquist.
    """
    fz = cfg.led_f3db_hz
    best = None
    for r in ratios:
        fp1 = r * fz
        fp2 = max(baud, 2 * fp1)
        c = replace(cfg, eq=flt.ctle(fz, fp1, fp2))
        res = analyze_nrz(c, baud, bits, sps)
        if best is None or res["ber"] < best[0]["ber"]:
            best = (res, {"fz_hz": fz, "fp1_hz": fp1, "fp2_hz": fp2, "peaking_ratio": r})
    return best


def analyze_pam4(
    cfg: LinkConfig, baud: float, sps: int = 32, ffe_taps: int = 0, n_pre: int = 1
) -> dict:
    """PAM4 (Gray, PRBS7 bit pairs, periodic over 127 symbols); BER ~= SER/2."""
    bits = np.tile(prbs(7), 2)
    sym = pam4_symbols(bits)
    sim = cfg.simulate(pam4_levels(sym), baud, sps, noise=False)
    v = sim["v_clean"]
    pulse = cfg.pulse_response(baud, sps, n_ui=max(64, len(sym)))
    ref = eye.cursor_index(pulse) % len(v)
    S = eye.phase_samples(v, sps, len(sym), ref)
    sig = _sigmas(cfg, sim["fs"], 4)
    g = 1.0
    if ffe_taps:
        acf = eqz.noise_acf_ui(cfg.h_noise(), 1 / baud, ffe_taps, baud * sps / 2, n_f=50_001)
        v0, v1 = cfg.voltage_levels()
        target = pam4_levels(sym) * (v1 - v0)
    best = (np.inf, None, None)
    for p in range(sps):
        s = S[p]
        gg = 1.0
        if ffe_taps:
            w = eqz.ffe_fit(s, target, ffe_taps, n_pre, float(np.mean(sig**2)), acf)
            gg = eqz.noise_gain(w, acf)
            s = eqz.ffe_apply_symbols(s, w, n_pre)
        ser = eye.stat_ser_pam(s, sym, sig * gg)
        if ser < best[0]:
            best = (ser, p, s)
            g = gg
    ser, p, s = best
    return {
        "ser": float(ser),
        "ber_approx": float(ser / 2),
        "bit_rate": 2 * baud,
        "best_phase": p,
        "eye_heights_isi": eye.pam4_eye_heights(s, sym, sig * g).tolist(),
        "v": v,
        "ref": ref,
    }


def max_rate(fn, rates: np.ndarray, target: float) -> float:
    """Largest rate r such that fn(r') <= target for every grid rate r' <= r."""
    ok = 0.0
    for r in rates:
        if fn(r) <= target:
            ok = r
        else:
            break
    return float(ok)


def required_power_dbm(
    cfg: LinkConfig, baud: float, target: float, lo=-30.0, hi=10.0, sps: int = 32, bits=None
) -> float:
    """Average received power [dBm] at which the statistical BER equals target."""

    def f(pdbm):
        c = replace(cfg, p_avg_w=1e-3 * 10 ** (pdbm / 10))
        return np.log10(max(analyze_nrz(c, baud, bits, sps)["ber"], 1e-300)) - np.log10(target)

    if f(hi) > 0:
        return float("nan")
    return float(optimize.brentq(f, lo, hi, xtol=1e-3))


def jitter_from_waveform(
    v: np.ndarray, threshold: float, fs: float, ui: float, p_hi: float = 0.02
) -> dict:
    t = jit.crossing_times(v, threshold, 1 / fs)
    e = jit.tie(t, ui)
    out = {
        "n_edges": int(len(e)),
        "tie_rms": float(e.std()),
        "tie_pp": float(e.max() - e.min()),
        "tie": e,
    }
    try:
        fit = jit.dual_dirac_fit(e, p_hi=p_hi)
        out.update({k: float(fit[k]) for k in ("rj", "dj_dd", "rj_left", "rj_right")})
        out["tj_1e12"] = float(jit.total_jitter(fit["dj_dd"], fit["rj"], 1e-12))
    except ValueError:
        out.update({"rj": np.nan, "dj_dd": np.nan, "tj_1e12": np.nan})
    return out


def scope_eye_metrics(v: np.ndarray, bits: np.ndarray, sps: int, ref: int) -> dict:
    """Scope-style pattern-locked eye metrics on a (noisy) waveform.

    Eye height = (mu1 - 3 sigma1) - (mu0 + 3 sigma0) at the phase maximising it;
    Q = (mu1 - mu0)/(sigma1 + sigma0) at the same phase.
    """
    n_sym = len(v) // sps
    b = np.resize(bits, n_sym)
    S = eye.phase_samples(v, sps, n_sym, ref)
    best = None
    for p in range(sps):
        o, z = S[p][b == 1], S[p][b == 0]
        eh = (o.mean() - 3 * o.std()) - (z.mean() + 3 * z.std())
        if best is None or eh > best[0]:
            q = (o.mean() - z.mean()) / (o.std() + z.std())
            best = (eh, p, q, 0.5 * (o.mean() + z.mean()))
    return {
        "eye_height_3sigma": float(best[0]),
        "phase": best[1],
        "q": float(best[2]),
        "ber_from_q": float(eye.q_to_ber(best[2])),
        "mid": float(best[3]),
    }
