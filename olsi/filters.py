"""Frequency-domain building blocks and FFT-based filtering."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import optimize, signal

FreqResp = Callable[[np.ndarray], np.ndarray]


def single_pole(f3db: float) -> FreqResp:
    """H(f) = 1 / (1 + j f / f3db): first-order low-pass (LED or receiver)."""
    return lambda f: 1.0 / (1.0 + 1j * np.asarray(f) / f3db)


def single_pole_highpass(fc: float) -> FreqResp:
    """AC-coupling high-pass H(f) = j f/fc / (1 + j f/fc)."""
    return lambda f: (1j * np.asarray(f) / fc) / (1.0 + 1j * np.asarray(f) / fc)


def bessel_thomson(f3db: float, order: int = 4) -> FreqResp:
    """Bessel-Thomson low-pass normalised to -3 dB at ``f3db``.

    A common idealisation of an oscilloscope / reference-receiver front end
    (maximally flat group delay, minimal overshoot).
    """
    b, a = signal.bessel(order, 2 * np.pi * f3db, btype="low", analog=True, norm="mag")

    def h(f):
        _, H = signal.freqs(b, a, worN=2 * np.pi * np.asarray(f, dtype=float))
        return H

    return h


def ctle(fz: float, fp1: float, fp2: float) -> FreqResp:
    """One-zero, two-pole CTLE with unity DC gain.

    H(f) = (1 + j f/fz) / ((1 + j f/fp1)(1 + j f/fp2)). Peaking ~ fp1/fz.
    """

    def h(f):
        f = np.asarray(f)
        return (1 + 1j * f / fz) / ((1 + 1j * f / fp1) * (1 + 1j * f / fp2))

    return h


def cascade(*hs: FreqResp) -> FreqResp:
    def h(f):
        out = np.ones_like(np.asarray(f, dtype=float), dtype=complex)
        for hi in hs:
            out = out * hi(f)
        return out

    return h


def apply_freq_response(x: np.ndarray, fs: float, h: FreqResp) -> np.ndarray:
    """Circularly filter real signal ``x`` (sample rate ``fs``) by H(f).

    Exact for a periodic input (e.g. an integer number of PRBS periods). For a
    non-periodic window, discard a guard interval at the start: for a causal
    H the circular wrap-around only corrupts the first impulse-response length.
    """
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return np.fft.irfft(np.fft.rfft(x) * h(f), n)


def impulse_response(h: FreqResp, fs: float, n: int) -> np.ndarray:
    """Discrete impulse response (length n) such that y = h * x."""
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return np.fft.irfft(h(f), n)


def f3db_numeric(h: FreqResp, f_ref: float, f_max: float) -> float:
    """First frequency above ``f_ref`` where |H| falls to |H(f_ref)|/sqrt(2)."""
    ref = abs(h(np.array([f_ref]))[0])
    target = ref / np.sqrt(2.0)
    grid = np.logspace(np.log10(f_ref), np.log10(f_max), 4000)
    mag = np.abs(h(grid))
    idx = np.nonzero(mag <= target)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    lo, hi = grid[max(i - 1, 0)], grid[i]
    return float(optimize.brentq(lambda ff: abs(h(np.array([ff]))[0]) - target, lo, hi))


def noise_bandwidth(h: FreqResp, f_max: float, n: int = 200_001) -> float:
    """Noise-equivalent bandwidth  int_0^fmax |H(f)|^2 df / |H(0)|^2  [Hz]."""
    f = np.linspace(0.0, f_max, n)
    mag2 = np.abs(h(f)) ** 2
    return float(np.trapezoid(mag2, f) / mag2[0])


def rise_time_10_90(step: np.ndarray, dt: float) -> float:
    """10-90 % rise time of a monotone-ish step response (linear interpolation)."""
    lo, hi = step[0], step[-1]
    y = (step - lo) / (hi - lo)

    def cross(level):
        i = int(np.argmax(y >= level))
        if i == 0:
            return 0.0
        return (i - 1 + (level - y[i - 1]) / (y[i] - y[i - 1])) * dt

    return cross(0.9) - cross(0.1)
