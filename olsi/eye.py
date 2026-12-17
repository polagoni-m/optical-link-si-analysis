"""Eye-diagram metrics, statistical BER, bathtub curves and error counting.

Statistical BER: given the *noiseless* sample s_k of every symbol (which
contains all ISI) and Gaussian noise sigma per transmitted level, the error
probability of each symbol is a Q-function of its distance to the decision
threshold(s). Averaging over a full PRBS period gives the exact BER of the
linear-ISI + Gaussian-noise model, down to arbitrarily small values.
"""

from __future__ import annotations

import numpy as np
from scipy import special

QFUNC = lambda x: special.ndtr(-np.asarray(x))  # noqa: E731  Q(x) = 1 - Phi(x)


def q_to_ber(q):
    """NRZ BER for Gaussian noise: BER = 0.5 erfc(Q / sqrt 2) = Q-function(Q)."""
    return 0.5 * special.erfc(np.asarray(q) / np.sqrt(2.0))


def ber_to_q(ber):
    return np.sqrt(2.0) * special.erfcinv(2.0 * np.asarray(ber))


def cursor_index(pulse: np.ndarray) -> int:
    """Sample index of the pulse-response peak (main cursor)."""
    return int(np.argmax(pulse))


def phase_samples(v: np.ndarray, sps: int, n_sym: int, ref: int) -> np.ndarray:
    """Array (sps, n_sym): sample of symbol k at phase offset p - sps//2.

    Symbol k is centred at sample  k*sps + ref  (circular indexing).
    """
    n = len(v)
    k = np.arange(n_sym) * sps
    offs = np.arange(sps) - sps // 2
    idx = (k[None, :] + ref + offs[:, None]) % n
    return v[idx]


# --------------------------------------------------------------------------
# NRZ statistical analysis
# --------------------------------------------------------------------------
def stat_ber_nrz(s, bits, sig0, sig1, thresholds) -> np.ndarray:
    """BER for each threshold, given noiseless samples ``s`` of ``bits``."""
    s = np.asarray(s)
    th = np.asarray(thresholds)[:, None]
    ones = s[bits == 1][None, :]
    zeros = s[bits == 0][None, :]
    e1 = QFUNC((ones - th) / sig1).sum(axis=1)
    e0 = QFUNC((th - zeros) / sig0).sum(axis=1)
    return (e0 + e1) / len(s)


def bathtub_nrz(samples_by_phase, bits, sig0, sig1, n_th: int = 161):
    """Min-over-threshold BER per phase -> (ber[phase], best_threshold[phase])."""
    lo, hi = np.min(samples_by_phase), np.max(samples_by_phase)
    th = np.linspace(lo, hi, n_th)
    out, best = [], []
    for s in samples_by_phase:
        b = stat_ber_nrz(s, bits, sig0, sig1, th)
        i = int(np.argmin(b))
        # local refinement around the coarse optimum
        fine = np.linspace(th[max(i - 1, 0)], th[min(i + 1, n_th - 1)], 41)
        bf = stat_ber_nrz(s, bits, sig0, sig1, fine)
        j = int(np.argmin(bf))
        out.append(bf[j])
        best.append(fine[j])
    return np.array(out), np.array(best)


def eye_height_nrz(s, bits, sig0, sig1, q: float = 0.0) -> float:
    """Inner eye height at one phase, shrunk by q*sigma on each rail.

    q = 0 gives the noiseless (ISI-only) inner eye opening; q = Q(BER) gives a
    worst-case-pattern eye height at that BER.
    """
    ones = s[bits == 1]
    zeros = s[bits == 0]
    return float(np.min(ones - q * sig1) - np.max(zeros + q * sig0))


def eye_width_from_bathtub(bathtub: np.ndarray, target: float, ui_frac_per_phase: float):
    """Width (UI) of the contiguous region around the minimum below ``target``.

    Interpolates log10(BER) linearly between phase points.
    """
    lb = np.log10(np.clip(bathtub, 1e-300, 1.0))
    lt = np.log10(target)
    i0 = int(np.argmin(lb))
    if lb[i0] > lt:
        return 0.0
    n = len(lb)

    def walk(step):
        i = i0
        while 0 <= i + step < n and lb[i + step] <= lt:
            i += step
        if not (0 <= i + step < n):
            return abs(i - i0) + 0.0
        frac = (lt - lb[i]) / (lb[i + step] - lb[i])
        return abs(i - i0) + frac

    return (walk(-1) + walk(+1)) * ui_frac_per_phase


# --------------------------------------------------------------------------
# M-PAM statistical SER (thresholds at midpoints of per-symbol mean levels)
# --------------------------------------------------------------------------
def stat_ser_pam(s, symbols, sigmas, n_levels: int = 4) -> float:
    s = np.asarray(s)
    means = np.array([s[symbols == m].mean() for m in range(n_levels)])
    th = 0.5 * (means[1:] + means[:-1])
    p = np.zeros_like(s)
    sig = np.asarray(sigmas)[symbols]
    upper = symbols < n_levels - 1
    lower = symbols > 0
    p[upper] += QFUNC((th[symbols[upper]] - s[upper]) / sig[upper])
    p[lower] += QFUNC((s[lower] - th[symbols[lower] - 1]) / sig[lower])
    return float(p.mean())


def pam4_eye_heights(s, symbols, sigmas, q: float = 0.0) -> np.ndarray:
    """Three inner eye heights of a PAM4 eye at one phase."""
    out = []
    for m in range(3):
        top = s[symbols == m + 1] - q * sigmas[m + 1]
        bot = s[symbols == m] + q * sigmas[m]
        out.append(np.min(top) - np.max(bot))
    return np.array(out)


# --------------------------------------------------------------------------
# Classic scope-style Q-factor and direct error counting
# --------------------------------------------------------------------------
def q_factor_from_samples(s_noisy, bits) -> float:
    ones = s_noisy[bits == 1]
    zeros = s_noisy[bits == 0]
    return float((ones.mean() - zeros.mean()) / (ones.std() + zeros.std()))


def count_errors(s_noisy, bits, threshold) -> int:
    return int(np.count_nonzero((s_noisy > threshold).astype(np.uint8) != bits))


def clopper_pearson(k: int, n: int, conf: float = 0.95):
    """Exact binomial confidence interval for an error rate k/n."""
    from scipy.stats import beta

    a = 1 - conf
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Eye-diagram image (2-D histogram over 2 UI)
# --------------------------------------------------------------------------
def eye_histogram(v, sps, ref, n_bins_v: int = 200, max_sym: int = 20000):
    n_sym = min(len(v) // sps - 2, max_sym)
    start = (ref - sps) % len(v)  # centre the eye on the cursor
    idx = (start + np.arange(n_sym)[:, None] * sps + np.arange(2 * sps)[None, :]) % len(v)
    traces = v[idx]
    t = np.tile(np.arange(2 * sps) / sps, n_sym)
    h, xe, ye = np.histogram2d(
        t,
        traces.ravel(),
        bins=[2 * sps, n_bins_v],
        range=[[0, 2], [traces.min(), traces.max()]],
    )
    return h.T, xe, ye
