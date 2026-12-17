"""Pseudo-random binary sequences and line coding (NRZ, PAM4)."""

from __future__ import annotations

import numpy as np

# ITU-T O.150 style polynomials x^k + x^m + 1
POLYNOMIALS = {7: 6, 9: 5, 11: 9, 15: 14, 23: 18, 31: 28}


def prbs(order: int, n_bits: int | None = None, seed: int | None = None) -> np.ndarray:
    """Generate PRBS-``order`` bits (uint8) with polynomial x^k + x^m + 1.

    Uses the Fibonacci recursion s[n] = s[n-m] XOR s[n-k], vectorised in blocks
    of ``m`` samples. ``n_bits`` defaults to one full period 2**order - 1.
    ``seed`` is the initial register content (non-zero), default all ones.
    """
    if order not in POLYNOMIALS:
        raise ValueError(f"unsupported PRBS order {order}")
    k, m = order, POLYNOMIALS[order]
    period = (1 << k) - 1
    if n_bits is None:
        n_bits = period
    if seed is None:
        seed = period  # all ones
    if not (0 < seed <= period):
        raise ValueError("seed must be a non-zero k-bit integer")
    s = np.empty(n_bits + k, dtype=np.uint8)
    s[:k] = [(seed >> i) & 1 for i in range(k)]
    n = k
    total = n_bits + k
    while n < total:
        blk = min(m, total - n)
        s[n : n + blk] = s[n - m : n - m + blk] ^ s[n - k : n - k + blk]
        n += blk
    return s[k:].copy()


def nrz_levels(bits: np.ndarray) -> np.ndarray:
    """Map bits {0,1} to unipolar levels {0.0, 1.0} (intensity modulation)."""
    return bits.astype(float)


GRAY_PAM4 = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}


def pam4_symbols(bits: np.ndarray) -> np.ndarray:
    """Gray-map bit pairs to PAM4 symbol indices 0..3."""
    b = bits[: len(bits) // 2 * 2].reshape(-1, 2)
    lut = np.array([[0, 1], [3, 2]])  # lut[msb, lsb]
    return lut[b[:, 0], b[:, 1]]


def pam4_levels(symbols: np.ndarray) -> np.ndarray:
    """Symbol index 0..3 -> unipolar intensity level {0, 1/3, 2/3, 1}."""
    return symbols.astype(float) / 3.0


def upsample_hold(levels: np.ndarray, sps: int) -> np.ndarray:
    """Zero-order-hold oversampling: each symbol repeated ``sps`` times."""
    return np.repeat(levels, sps)
