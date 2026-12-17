"""Small-signal optical link model: driver/channel -> LED -> PD + TIA.

Signal path (all linear, small-signal):

    symbols --ZOH--> [electrical channel] --> [LED pole] --> optical power
      --> photocurrent R*P --(+ shot, RIN, TIA input noise)--> [Rx pole]
      --> [optional CTLE] --> x transimpedance G --> volts

Noise sources are white current-noise densities at the photodiode node, so
they are shaped by the receiver (and CTLE) but *not* by the LED.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import filters as flt
from .params import ASSUMPTIONS, Q_E, RECEIVER, input_noise_current_density
from .prbs import upsample_hold


@dataclass
class LinkConfig:
    led_f3db_hz: float
    p_avg_w: float
    er_db: float = ASSUMPTIONS["extinction_ratio_db"]
    rx_f3db_hz: float = RECEIVER["f_high_hz"]
    responsivity: float = RECEIVER["responsivity_A_per_W_450nm"]
    transimpedance: float = RECEIVER["transimpedance_V_per_A"]
    in_density: float = input_noise_current_density()
    rin_db_hz: float | None = None
    channel: flt.FreqResp | None = None  # electrical channel ahead of the LED
    eq: flt.FreqResp | None = None  # analogue equaliser after the TIA
    include_ac_coupling: bool = False  # 10 kHz HP; negligible at >=100 Mb/s

    # ---------------- levels -------------------------------------------
    def optical_levels(self) -> tuple[float, float]:
        """(P0, P1) [W] from average power and extinction ratio P1/P0."""
        r = 10 ** (self.er_db / 10)
        p1 = 2 * self.p_avg_w * r / (r + 1)
        p0 = 2 * self.p_avg_w / (r + 1)
        return p0, p1

    def current_levels(self) -> tuple[float, float]:
        p0, p1 = self.optical_levels()
        return self.responsivity * p0, self.responsivity * p1

    def voltage_levels(self) -> tuple[float, float]:
        i0, i1 = self.current_levels()
        return self.transimpedance * i0, self.transimpedance * i1

    def oma_w(self) -> float:
        p0, p1 = self.optical_levels()
        return p1 - p0

    # ---------------- transfer functions -------------------------------
    def h_rx(self) -> flt.FreqResp:
        parts = [flt.single_pole(self.rx_f3db_hz)]
        if self.include_ac_coupling:
            parts.append(flt.single_pole_highpass(RECEIVER["f_low_hz"]))
        if self.eq is not None:
            parts.append(self.eq)
        return flt.cascade(*parts)

    def h_signal(self) -> flt.FreqResp:
        parts = [flt.single_pole(self.led_f3db_hz), self.h_rx()]
        if self.channel is not None:
            parts.insert(0, self.channel)
        return flt.cascade(*parts)

    def h_noise(self) -> flt.FreqResp:
        return self.h_rx()

    # ---------------- noise --------------------------------------------
    def current_noise_psd(self, i_dc: float) -> float:
        """One-sided input current-noise PSD [A^2/Hz] at photocurrent i_dc."""
        s = self.in_density**2 + 2 * Q_E * i_dc
        if self.rin_db_hz is not None:
            s += 10 ** (self.rin_db_hz / 10) * i_dc**2
        return s

    def noise_bw(self, f_max: float | None = None) -> float:
        f_max = f_max or 200 * self.rx_f3db_hz
        return flt.noise_bandwidth(self.h_noise(), f_max)

    def sigma_v(self, i_dc: float, f_max: float | None = None) -> float:
        """RMS output noise voltage for a steady photocurrent ``i_dc``."""
        return self.transimpedance * np.sqrt(self.current_noise_psd(i_dc) * self.noise_bw(f_max))

    def sigma_levels(self, n_levels: int = 2, f_max: float | None = None) -> np.ndarray:
        """Output RMS noise for each of ``n_levels`` equally spaced levels."""
        i0, i1 = self.current_levels()
        ilev = i0 + (i1 - i0) * np.arange(n_levels) / (n_levels - 1)
        nbw = self.noise_bw(f_max)
        return np.array(
            [self.transimpedance * np.sqrt(self.current_noise_psd(i) * nbw) for i in ilev]
        )

    # ---------------- time domain --------------------------------------
    def simulate(
        self,
        levels: np.ndarray,
        baud: float,
        sps: int,
        rng: np.random.Generator | None = None,
        noise: bool = True,
    ) -> dict:
        """Simulate the output voltage for unipolar symbol levels in [0, 1].

        The input is treated as periodic (circular filtering), which is exact
        for whole PRBS periods. Returns noiseless and noisy waveforms.
        """
        fs = baud * sps
        x = upsample_hold(np.asarray(levels, float), sps)
        drive = flt.apply_freq_response(
            x,
            fs,
            flt.cascade(
                *([self.channel] if self.channel is not None else []),
                flt.single_pole(self.led_f3db_hz),
            ),
        )
        i0, i1 = self.current_levels()
        i_ph = i0 + (i1 - i0) * drive  # photocurrent before receiver
        hrx = self.h_rx()
        v_clean = self.transimpedance * flt.apply_freq_response(i_ph, fs, hrx)
        out = {"fs": fs, "sps": sps, "baud": baud, "v_clean": v_clean}
        if noise:
            rng = rng or np.random.default_rng(0)
            n = len(x)
            # one-sided PSD -> per-sample variance. Discrete white noise only
            # covers 0..fs/2, so rescale it to carry the full analogue noise
            # power of the receiver (same sigma as :meth:`sigma_levels`).
            band_fix = np.sqrt(self.noise_bw() / self.noise_bw(fs / 2.0))
            scale = np.sqrt(fs / 2.0) * band_fix
            i_pos = np.clip(i_ph, 0.0, None)
            noise_i = scale * (
                self.in_density * rng.standard_normal(n)
                + np.sqrt(2 * Q_E * i_pos) * rng.standard_normal(n)
            )
            if self.rin_db_hz is not None:
                noise_i += (
                    scale * np.sqrt(10 ** (self.rin_db_hz / 10)) * i_pos * (rng.standard_normal(n))
                )
            v_noise = self.transimpedance * flt.apply_freq_response(noise_i, fs, hrx)
            out["v"] = v_clean + v_noise
        return out

    def pulse_response(self, baud: float, sps: int, n_ui: int = 256) -> np.ndarray:
        """Response (volts above the '0' level) to one isolated symbol."""
        x = np.zeros(n_ui)
        x[0] = 1.0
        fs = baud * sps
        i0, i1 = self.current_levels()
        y = flt.apply_freq_response(upsample_hold(x, sps), fs, self.h_signal())
        return self.transimpedance * (i1 - i0) * y
