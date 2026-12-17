"""Cited device parameters.

Every number in this module is either quoted from a published source or
read off a published figure. Values read off a figure are marked
``digitized`` and carry an estimated reading uncertainty. Anything that is
*not* from a source is an explicit modelling assumption and lives in
:data:`ASSUMPTIONS`, so it can never be mistaken for a cited value.

Sources
-------
[F16] R. X. G. Ferreira et al., "High Bandwidth GaN-Based Micro-LEDs for
      Multi-Gb/s Visible Light Communications", IEEE Photonics Technology
      Letters 28(19), 2023-2026 (2016). DOI: 10.1109/LPT.2016.2581318.
      Open access, Creative Commons Attribution 3.0.
[FEMTO] FEMTO Messtechnik, datasheet "HSPR-X-I-1G4-SI Ultra High Speed
      Photoreceiver with Si-PIN Photodiode", rev. R4 (06 May 2024),
      distributed by Laser Components. Successor of the HSA-X-S-1G4-SI
      receiver used in [F16].
"""

from __future__ import annotations

import numpy as np

Q_E = 1.602176634e-19  # elementary charge [C] (exact, SI 2019)

# ---------------------------------------------------------------------------
# Micro-LED E-O bandwidth vs injected current density, [F16] Fig. 3.
# Digitized by eye from the published figure (rendered at 400 dpi);
# estimated reading uncertainty +-10 MHz and +-0.1 kA/cm^2. The last point of
# each series is replaced by the value stated in the text / caption
# (833 MHz for LED A, 397 MHz for LED B).
# ---------------------------------------------------------------------------
LED_A = {
    "name": "LED A",
    "source": "[F16] DOI 10.1109/LPT.2016.2581318, Fig. 3 (digitized) + text",
    "active_area_um2": 435.0,  # [F16] Sec. II
    "equiv_diameter_um": 24.0,  # [F16] Sec. II
    "wavelength_nm": 450.0,  # nominal peak, [F16] Sec. I
    "J_kA_cm2": np.array([2.29, 4.58, 6.88, 9.18, 11.49, 13.78, 16.07]),
    "f3db_MHz": np.array([300.0, 421.0, 542.0, 678.0, 803.0, 826.0, 833.0]),
    # [F16] Sec. III-B: differential carrier lifetime 0.19 ns at 19.5 kA/cm^2
    "tau_diff_ns_reported": 0.19,
    "max_dc_J_kA_cm2": 19.5,  # [F16] Sec. III-A
}

LED_B = {
    "name": "LED B",
    "source": "[F16] DOI 10.1109/LPT.2016.2581318, Fig. 3 (digitized) + text",
    "active_area_um2": 1369.0,
    "equiv_diameter_um": 42.0,
    "wavelength_nm": 450.0,
    "J_kA_cm2": np.array([0.74, 1.45, 2.22, 2.98, 3.72, 4.48, 5.20, 5.91, 6.68, 7.41, 8.15]),
    "f3db_MHz": np.array(
        [91.0, 134.0, 177.0, 197.0, 234.0, 260.0, 283.0, 302.0, 337.0, 367.0, 397.0]
    ),
    "tau_diff_ns_reported": 0.40,  # at 8.7 kA/cm^2, [F16] Sec. III-B
    "max_dc_J_kA_cm2": 8.7,
}

# [F16] operating point used as a plausibility cross-check (not a validation):
# OOK, no equalisation, BER 1e-9 at 1.7 Gb/s at -6 dBm received optical power,
# LED A, Femto HSA-X-S-1G4-SI receiver (1.4 GHz). [F16] Sec. IV-A, Fig. 4.
F16_OOK_POINT = {"rate_gbps": 1.7, "ber": 1e-9, "p_rx_dbm": -6.0}

# ---------------------------------------------------------------------------
# Photoreceiver, [FEMTO] datasheet specification table (V_S=+15 V, 25 C,
# 50 ohm load).
# ---------------------------------------------------------------------------
RECEIVER = {
    "name": "Femto HSPR-X-I-1G4-SI (Si-PIN + TIA)",
    "source": "[FEMTO] datasheet rev. R4, 06 May 2024",
    "transimpedance_V_per_A": 5.0e3,
    "f_low_hz": 10e3,  # lower -3 dB cut-off (AC coupled)
    "f_high_hz": 1.4e9,  # upper -3 dB cut-off (+-15 %)
    "rise_time_s": 250e-12,  # 10-90 %, (+-15 %)
    "nep_W_per_rtHz_760nm": 19e-12,  # at 760 nm, 100 MHz
    "responsivity_A_per_W_760nm": 0.51,  # max sensitivity, typ.
    # Read off the datasheet spectral-response plot at 450 nm (digitized,
    # +-0.02 A/W):
    "responsivity_A_per_W_450nm": 0.18,
    "output_noise_Vrms": 2.5e-3,  # no light, 4 GHz measurement bandwidth
    "output_noise_meas_bw_hz": 4e9,
    "active_diameter_um": 400.0,
    "max_linear_input_W": 390e-6,  # AC, linear amplification, at 760 nm
}

# ---------------------------------------------------------------------------
# Explicit modelling assumptions (NOT from any source).
# ---------------------------------------------------------------------------
ASSUMPTIONS = {
    "extinction_ratio_db": 6.0,
    "rin_db_per_hz": None,  # LED intensity noise: off by default, swept as what-if
    "receiver_noise_white": True,  # NEP quoted at 100 MHz only; assumed flat
    "led_single_pole": True,
    "receiver_single_pole": True,
}


def input_noise_current_density(rx: dict = RECEIVER) -> float:
    """Input-referred noise current density [A/sqrt(Hz)] from the datasheet NEP.

    NEP is quoted in optical watts at 760 nm, so i_n = NEP * R(760 nm). This
    quantity is wavelength-independent; at 450 nm the equivalent NEP is
    i_n / R(450 nm).
    """
    return rx["nep_W_per_rtHz_760nm"] * rx["responsivity_A_per_W_760nm"]


def led_f3db_hz(led: dict, J_kA_cm2: float) -> float:
    """E-O -3 dB bandwidth at current density J by monotone interpolation of
    the digitized data (no extrapolation beyond the published range)."""
    from scipy.interpolate import PchipInterpolator

    J = np.asarray(led["J_kA_cm2"])
    f = np.asarray(led["f3db_MHz"])
    if not (J[0] <= J_kA_cm2 <= J[-1]):
        raise ValueError(f"J={J_kA_cm2} kA/cm^2 outside published range [{J[0]}, {J[-1]}]")
    return float(PchipInterpolator(J, f)(J_kA_cm2)) * 1e6


def tau_from_f3db(f3db_hz: float) -> float:
    """Effective differential carrier lifetime of a single-pole LED.

    For H(f) = 1/(1 + j 2 pi f tau) the -3 dB frequency of the detected
    small-signal response is 1/(2 pi tau). [F16] uses the same relation
    (833 MHz -> 0.19 ns, 397 MHz -> 0.40 ns).
    """
    return 1.0 / (2.0 * np.pi * f3db_hz)


def fit_power_law(J, f):
    """Least-squares fit of f = a * J**b in log-log space. Returns (a, b)."""
    b, loga = np.polyfit(np.log(J), np.log(f), 1)
    return float(np.exp(loga)), float(b)


def dbm_to_w(p_dbm: float) -> float:
    return 1e-3 * 10.0 ** (p_dbm / 10.0)


def w_to_dbm(p_w: float) -> float:
    return 10.0 * np.log10(p_w / 1e-3)
