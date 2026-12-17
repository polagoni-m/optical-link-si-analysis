"""Idealised real-time oscilloscope front end, for measurement-bias studies.

Model (each element is a deliberate simplification, see README):
  1. analogue bandwidth: 4th-order Bessel-Thomson low-pass at ``bw_hz``;
  2. real-time sampling at ``fs_hz`` with optional Gaussian sample-clock
     (aperture) jitter;
  3. ADC: effective number of bits modelled as additive Gaussian noise with
     the same RMS as an ideal quantiser of that resolution over ``full_scale``
     (sigma = FS / (2^ENOB * sqrt(12)));
  4. sin(x)/x (band-limited FFT) interpolation back onto the fine time grid,
     as scope software does before edge/eye measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from . import filters as flt


@dataclass
class Scope:
    bw_hz: float
    fs_hz: float
    enob: float | None = None
    full_scale_v: float = 1.0
    aperture_jitter_s: float = 0.0
    order: int = 4

    def adc_sigma(self) -> float:
        if self.enob is None:
            return 0.0
        return self.full_scale_v / (2**self.enob * np.sqrt(12.0))

    def acquire(self, v: np.ndarray, fs_sim: float, rng: np.random.Generator) -> np.ndarray:
        """Return the scope's reconstructed waveform on the simulation grid.

        ``v`` is treated as one period of a periodic signal; its duration must
        contain an integer number of scope samples.
        """
        n = len(v)
        dur = n / fs_sim
        n_s = int(round(dur * self.fs_hz))
        if abs(n_s - dur * self.fs_hz) > 1e-6:
            raise ValueError("record length must hold an integer number of scope samples")
        y = flt.apply_freq_response(v, fs_sim, flt.bessel_thomson(self.bw_hz, self.order))
        t0 = rng.uniform(0, 1.0 / self.fs_hz)  # random trigger-to-sample phase
        ts = t0 + np.arange(n_s) / self.fs_hz
        if self.aperture_jitter_s > 0:
            ts = ts + self.aperture_jitter_s * rng.standard_normal(n_s)
        tg = np.arange(n + 1) / fs_sim
        ys = np.interp(ts % dur, tg, np.r_[y, y[0]])
        sig = self.adc_sigma()
        if sig > 0:
            ys = ys + sig * rng.standard_normal(n_s)
        # band-limited reconstruction on the fine grid; undo the t0 shift
        rec = signal.resample(ys, n)  # rec[k] is the value at t0 + k / fs_sim
        return flt.apply_freq_response(rec, fs_sim, lambda f: np.exp(-2j * np.pi * f * t0))
