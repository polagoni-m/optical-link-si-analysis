"""Edge extraction, time-interval error (TIE) and dual-Dirac jitter fits."""

from __future__ import annotations

import numpy as np
from scipy import stats


def crossing_times(v: np.ndarray, threshold: float, dt: float) -> np.ndarray:
    """Threshold-crossing times (both edges) by linear interpolation."""
    a = v[:-1] - threshold
    b = v[1:] - threshold
    i = np.nonzero((a < 0) != (b < 0))[0]
    frac = a[i] / (a[i] - b[i])
    return (i + frac) * dt


def tie(times: np.ndarray, ui: float) -> np.ndarray:
    """TIE relative to an ideal clock whose phase is the circular mean.

    This is a constant-frequency 'golden' clock, i.e. no CDR tracking.
    """
    ph = 2 * np.pi * (times / ui)
    c = np.angle(np.mean(np.exp(1j * ph))) / (2 * np.pi)  # in UI
    x = times / ui - c
    return (x - np.round(x)) * ui


def dual_dirac_fit(
    t: np.ndarray, p_lo: float | None = None, p_hi: float = 0.02, rho: float = 0.5
) -> dict:
    """Fit the dual-Dirac model to the tails of a jitter distribution.

    Each tail is modelled as rho * Gaussian(mu, sigma); on the Q-scale
    Phi^-1(F/rho) is linear in t. Returns RJ (average of the tail sigmas),
    DJ_dd = mu_R - mu_L, and the fit residual.
    """
    x = np.sort(np.asarray(t))
    n = len(x)
    if p_lo is None:
        p_lo = max(20.0 / n, 1e-7)
    F = (np.arange(1, n + 1) - 0.5) / n
    left = (F >= p_lo) & (F <= p_hi)
    right = ((1 - F) >= p_lo) & ((1 - F) <= p_hi)
    if left.sum() < 5 or right.sum() < 5:
        raise ValueError("not enough tail samples for a dual-Dirac fit")
    zl = stats.norm.ppf(F[left] / rho)
    zr = stats.norm.ppf((1 - F[right]) / rho)
    sl, ml = np.polyfit(zl, x[left], 1)  # x = mu_L + sigma_L * z  (z < 0)
    sr_neg, mr = np.polyfit(zr, x[right], 1)  # x = mu_R - sigma_R * z
    sr = -sr_neg
    return {
        "rj": 0.5 * (sl + sr),
        "rj_left": sl,
        "rj_right": sr,
        "dj_dd": mr - ml,
        "mu_left": ml,
        "mu_right": mr,
        "n": n,
    }


def total_jitter(dj_dd: float, rj: float, ber: float = 1e-12, transition_density: float = 0.5):
    """TJ(BER) = DJ_dd + 2 Q(BER) RJ, with Q including the transition density."""
    q = stats.norm.isf(ber / (2 * transition_density))
    return dj_dd + 2 * q * rj


def synth_dual_dirac(n: int, dj: float, rj: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic jitter: +-dj/2 equiprobable Diracs convolved with N(0, rj)."""
    return rng.choice([-dj / 2, dj / 2], size=n) + rj * rng.standard_normal(n)
