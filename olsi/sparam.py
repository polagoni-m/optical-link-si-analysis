"""Touchstone channel handling (needs scikit-rf).

Turns a 4-port single-ended S-parameter file into a differential
through-response SDD21(f) and a :data:`olsi.filters.FreqResp` usable in the
link model. The mixed-mode conversion assumes both pairs are terminated in
the reference impedance (50 ohm single-ended / 100 ohm differential), i.e. no
driver/LED impedance mismatch is modelled.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sdd21(path: str | Path, in_pair=(0, 1), out_pair=(3, 2)):
    """Return (f [Hz], SDD21, SDD11) from a single-ended 4-port file.

    ``in_pair`` / ``out_pair`` are (positive, negative) 0-based port indices.
    Ports are re-ordered to [in+, in-, out+, out-]: scikit-rf's se2gmm(p=2)
    pairs consecutive ports, giving mixed-mode order [D1, D2, C1, C2]
    (checked against :func:`sdd21_from_se` in the tests).
    """
    import skrf as rf

    raw = rf.Network(str(path))
    order = [in_pair[0], in_pair[1], out_pair[0], out_pair[1]]
    s = raw.s[:, order][:, :, order]
    gmm = rf.Network(frequency=raw.frequency, s=s, z0=raw.z0[:, order])
    gmm.se2gmm(p=2)
    return raw.f.copy(), gmm.s[:, 1, 0].copy(), gmm.s[:, 0, 0].copy()


def sdd21_from_se(s: np.ndarray, in_pair=(0, 1), out_pair=(3, 2)) -> np.ndarray:
    """Closed-form SDD21 = (S_p+,i+ - S_p+,i- - S_p-,i+ + S_p-,i-) / 2.

    ``s`` has shape (n_f, 4, 4); valid for equal, real reference impedances.
    """
    ip, im = in_pair
    op, om = out_pair
    return 0.5 * (s[:, op, ip] - s[:, op, im] - s[:, om, ip] + s[:, om, im])


def channel_response(f_data: np.ndarray, h_data: np.ndarray):
    """FreqResp interpolating |H| (dB) and unwrapped phase; zero above f_max.

    Hermitian symmetry is implicit (only f >= 0 is ever requested by rfft).
    """
    mag_db = 20 * np.log10(np.maximum(np.abs(h_data), 1e-12))
    ph = np.unwrap(np.angle(h_data))
    fmax = f_data[-1]

    def h(f):
        f = np.asarray(f, dtype=float)
        m = np.interp(f, f_data, mag_db)
        p = np.interp(f, f_data, ph)
        out = 10 ** (m / 20) * np.exp(1j * p)
        out = np.where(f <= fmax, out, 0.0)
        return out

    return h


def insertion_loss_db(f_data, h_data, f_query):
    return -20 * np.log10(np.interp(f_query, f_data, np.abs(h_data)))
