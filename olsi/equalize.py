"""Feed-forward equaliser (T-spaced FIR) fitted by regularised least squares.

The taps minimise  E|z_k - d_k|^2  where z = X w are the equalised samples at
the chosen phase and d the (centred) ideal levels. Adding the receiver-noise
autocorrelation matrix to the normal equations turns zero-forcing LS into an
MMSE solution, which avoids blowing up the noise.
"""

from __future__ import annotations

import numpy as np

from .filters import FreqResp


def noise_acf_ui(
    h_noise: FreqResp, ui: float, n_lags: int, f_max: float, n_f: int = 200_001
) -> np.ndarray:
    """Normalised autocorrelation of receiver-shaped white noise at k*UI lags."""
    f = np.linspace(0.0, f_max, n_f)
    g = np.abs(h_noise(f)) ** 2
    r = np.array([np.trapezoid(g * np.cos(2 * np.pi * f * k * ui), f) for k in range(n_lags)])
    return r / r[0]


def design_matrix(y: np.ndarray, n_taps: int, n_pre: int) -> np.ndarray:
    """Circular design matrix: column j is y delayed by (j - n_pre) symbols."""
    return np.stack([np.roll(y, j - n_pre) for j in range(n_taps)], axis=1)


def ffe_fit(
    y: np.ndarray,
    target: np.ndarray,
    n_taps: int,
    n_pre: int,
    noise_var: float = 0.0,
    acf: np.ndarray | None = None,
) -> np.ndarray:
    """MMSE / LS FFE taps for symbol-spaced samples ``y`` (one per symbol)."""
    yc = y - y.mean()
    d = target - target.mean()
    X = design_matrix(yc, n_taps, n_pre)
    A = X.T @ X / len(y)
    if noise_var > 0:
        if acf is None:
            acf = np.r_[1.0, np.zeros(n_taps - 1)]
        R = noise_var * acf[np.abs(np.subtract.outer(np.arange(n_taps), np.arange(n_taps)))]
        A = A + R
    b = X.T @ d / len(y)
    return np.linalg.solve(A, b)


def ffe_apply_symbols(y: np.ndarray, w: np.ndarray, n_pre: int) -> np.ndarray:
    return design_matrix(y - y.mean(), len(w), n_pre) @ w


def ffe_apply_waveform(v: np.ndarray, w: np.ndarray, n_pre: int, sps: int) -> np.ndarray:
    """Apply T-spaced FFE to an oversampled waveform (for eye plots / jitter)."""
    vc = v - v.mean()
    return sum(wj * np.roll(vc, (j - n_pre) * sps) for j, wj in enumerate(w))


def noise_gain(w: np.ndarray, acf: np.ndarray) -> float:
    """sigma_out / sigma_in for coloured noise with normalised ACF ``acf``."""
    n = len(w)
    R = acf[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    return float(np.sqrt(w @ R @ w))
