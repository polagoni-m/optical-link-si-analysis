# optical-link-si-analysis

![Simulated NRZ eye diagram building up at 1.7 Gb/s](figures/demo.gif)

*Simulated micro-LED optical link: NRZ eye diagram accumulating trace by trace at 1.7 Gb/s, -6 dBm received power (`olsi.link.LinkConfig.simulate` at the `scripts/run_all.py` operating point, PRBS7, seed 2026)*

Simulation and analysis of a short-reach **micro-LED optical link**, looked at
the way a high-speed test engineer would: small-signal bandwidth, eye diagrams,
jitter decomposition, BER (statistical and by error counting), bathtub curves,
maximum data rate, equalisation (CTLE / FFE), a measured S-parameter channel,
and how an oscilloscope front end biases eye and jitter measurements.

> **Simulation and analysis only — no optical hardware, no lab measurements.**
> Device parameters come from one published micro-LED paper and one
> photoreceiver datasheet (cited below). They were not measured by me. Results
> are what this model predicts, not what a real link does.

## Why

Micro-LED arrays are being developed as parallel optical interconnects. Testing them
means measuring modulation bandwidth, eye quality, jitter and BER, and knowing
how much of the result comes from the measurement setup. This repo is a
self-contained way to work through those questions with numbers I can trace
back to a source.

## Model

```
 PRBS / PAM4 symbols
        |  zero-order hold, N samples/UI
        v
 [electrical channel]  optional: measured HDMI-cable SDD21 (Touchstone)
        v
 [micro-LED]   H_led(f) = 1 / (1 + j f / f_led),  f_led = 1/(2 pi tau_diff)
        |      f_led(J) interpolated from Ferreira et al. 2016, Fig. 3
        v      optical power P0..P1 (avg power, extinction ratio)
 [Si PIN photodiode]  I = R * P,  R(450 nm) = 0.18 A/W
        |  + noise (white current PSD at the PD node):
        |      TIA input noise  i_n^2   (from datasheet NEP)
        |      shot noise       2 q I   (level dependent)
        |      RIN * I^2        (what-if only, off by default)
        v
 [TIA]  5 kOhm, single pole at 1.4 GHz  (receiver also shapes the noise)
        v
 [optional CTLE]  zero at the LED pole, two poles above it
        v
 [optional scope front end]  Bessel-Thomson BW, real-time sampling,
        |                    ENOB noise, sin(x)/x reconstruction
        v
 eye / BER / jitter analysis   (optional T-spaced MMSE FFE)
```

Code: `olsi/` (`params.py`: every cited number, `link.py`: model,
`eye.py`, `jitter.py`, `equalize.py`, `scope.py`, `sparam.py`, `analysis.py`).
`scripts/run_all.py` produces all results and figures.

### BER methods

* **Statistical BER.** I take the noiseless sample of every bit in a periodic PRBS
  (this includes all ISI) and add Gaussian noise with the level-dependent sigma.
  Each bit then has an error probability given by the Q-function, and I average
  over the pattern. This is exact for the linear-ISI plus Gaussian-noise model and
  works down to any BER. The threshold is optimised at every sampling phase to
  build the bathtub curve. The noise sigma uses the receiver's full analogue
  noise bandwidth (2.19 GHz), not the simulation's Nyquist band, and the
  time-domain noise is scaled to the same sigma. Where the BER underflows to the
  same value at several phases, the phase with the largest eye at 1e-12 is used.
* **Direct error counting.** Noisy waveforms (PRBS15, 40 seeds, 1.31 M bits per
  point) are sampled at the optimum phase and threshold, and errors are counted.
  I report Clopper-Pearson 95 % intervals.
* **Q-factor.** Q = (mu1 - mu0) / (sigma1 + sigma0) from the noisy samples, and
  BER = 0.5 erfc(Q / sqrt 2).

## Cited parameters

| Quantity | Value | Source |
|---|---|---|
| LED A active area / equiv. diameter | 435 um^2 / 24 um | [F16] Sec. II |
| LED B active area / equiv. diameter | 1369 um^2 / 42 um | [F16] Sec. II |
| Emission wavelength | 450 nm (nominal) | [F16] |
| E-O bandwidth vs current density | 7 (A) + 11 (B) points, 91–833 MHz | [F16] Fig. 3, **digitized by eye** (±10 MHz, ±0.1 kA/cm^2); end points from text (833 / 397 MHz) |
| Differential carrier lifetime | 0.19 ns (A, 19.5 kA/cm^2), 0.40 ns (B, 8.7 kA/cm^2) | [F16] Sec. III-B |
| Reported OOK operating point | 1.7 Gb/s, BER 1e-9 at -6 dBm received, no EQ | [F16] Sec. IV-A |
| Receiver transimpedance | 5.0e3 V/A | [FEMTO] |
| Receiver bandwidth | 10 kHz – 1.4 GHz (±15 %) | [FEMTO] |
| Rise/fall time | 250 ps | [FEMTO] |
| NEP | 19 pW/rtHz at 760 nm, 100 MHz | [FEMTO] |
| Responsivity | 0.51 A/W at 760 nm; 0.18 A/W at 450 nm (read off the spectral plot, ±0.02) | [FEMTO] |
| Output noise (dark) | 2.5 mV rms (4 GHz meas. BW) | [FEMTO] |

**Assumptions (not from any source):** extinction ratio 6 dB, average received
power -6 dBm (the [F16] operating point), receiver noise flat with frequency
(the NEP is only quoted at 100 MHz), single-pole LED and receiver, linear
(small-signal) LED, no RIN unless swept.

**Consistency checks on the receiver model** (`results/summary.json -> bandwidth.noise_check`):
a single pole at 1.4 GHz gives a 10–90 % rise time of 249.8 ps (datasheet: 250 ps).
The datasheet NEP gives an input noise of 9.69 pA/rtHz, and the model's output noise
is 2.27 mV rms (datasheet: 2.5 mV rms over a 4 GHz measurement bandwidth). The model
uses 0.51 A/W × 19 pW/rtHz = 9.69 pA/rtHz, which corresponds to an optical NEP of
53.8 pW/rtHz at 450 nm.

## Results

All numbers below are copied from `results/summary.json` and the CSVs next to it.
They come from `python scripts/run_all.py`, which is deterministic (fixed seeds).

### 1. Bandwidth vs LED size and current density

![LED bandwidth](figures/fig01_led_bandwidth_vs_J.png)

A power law f3dB = a·J^b fitted to the digitized data gives **b = 0.61 (LED A,
J ≤ 11.5 kA/cm^2) and b = 0.60 (LED B)**. That is close to the J^0.5 expected when
radiative recombination dominates. LED A saturates above about 11.5 kA/cm^2.

| Operating point | f_LED (MHz) | tau_eff (ns) | Link (LED + Rx) f3dB (MHz) |
|---|---|---|---|
| LED A @ 16.07 kA/cm^2 | 833 | 0.191 | 663 |
| LED A @ 6.88 kA/cm^2 | 542 | 0.294 | 481 |
| LED A @ 2.29 kA/cm^2 | 300 | 0.531 | 288 |
| LED B @ 8.15 kA/cm^2 | 397 | 0.401 | 370 |
| LED B @ 2.98 kA/cm^2 | 197 | 0.808 | 193 |

Adding the 10 kHz AC coupling changes these by less than 1 MHz.

![chain response](figures/fig02_chain_response.png)

**Noise budget at -6 dBm, ER 6 dB:** photocurrents are 18.2 / 72.3 uA, and the
noise bandwidth is 2.19 GHz. The TIA contributes 2.27 mV rms. Shot noise
contributes 0.56 mV ('0') and 1.13 mV ('1'). The receiver's own noise dominates.
The RIN what-if moves the 1e-12 sensitivity at 1.7 Gb/s from -14.36 dBm (no RIN)
to -14.22 dBm at -130 dB/Hz and to -13.90 dBm at -125 dB/Hz.

### 2. Eyes, BER, jitter at 1.7 Gb/s (LED A, 833 MHz, -6 dBm)

![eyes](figures/fig03_eyes_prbs.png)

| Pattern | ISI-only eye height | eye height @1e-12 | eye width @1e-12 |
|---|---|---|---|
| PRBS7 | 215.4 mV | 181.1 mV | 0.838 UI |
| PRBS15 | 215.4 mV | 181.1 mV | 0.838 UI |
| PRBS31 (2^16-bit window) | 215.4 mV | 181.1 mV | 0.838 UI |

The pattern length makes almost no difference here because the LED + receiver
memory is only a few UI. For the slowest LED (B @ 2.98 kA/cm^2) at 1 Gb/s, the
ISI-only eye goes from 93.1 mV (PRBS7) to 92.9 mV (PRBS15/31). A linear model has
no thermal or bias-dependent memory, so longer patterns cannot reveal much more.

![bathtub](figures/fig04_bathtub.png)

**Statistical BER vs direct error counting** (LED A, 1.7 Gb/s, PRBS15, at the
power where the statistical BER hits each target):

| P_rx (dBm) | statistical BER | counted errors / bits | counted BER [95 % CI] | BER from Q |
|---|---|---|---|---|
| -19.48 | 9.95e-3 | 13149 / 1 310 680 | 1.003e-2 [9.86e-3, 1.02e-2] | 1.00e-2 |
| -18.16 | 9.94e-4 | 1269 / 1 310 680 | 9.68e-4 [9.16e-4, 1.02e-3] | 1.04e-3 |
| -17.29 | 9.93e-5 | 125 / 1 310 680 | 9.54e-5 [7.94e-5, 1.14e-4] | 1.24e-4 |
| -16.65 | 9.92e-6 | 18 / 1 310 680 | 1.37e-5 [8.14e-6, 2.17e-5] | 1.70e-5 |

The statistical prediction falls inside every counted confidence interval. The
Q-factor estimate drifts pessimistic at low BER because it lumps ISI into a
Gaussian sigma.

![BER vs power](figures/fig05_ber_vs_power.png)

**Sensitivity at 1.7 Gb/s** (average power for BER 1e-9 / 1e-12): LED A 833 MHz
needs -15.1 / -14.4 dBm, LED A 542 MHz -13.8 / -13.1 dBm, LED A 300 MHz
-9.5 / -8.6 dBm, and LED B 397 MHz -12.2 / -11.4 dBm. LED B at 197 MHz does not
reach 1e-9 at 1.7 Gb/s at any power up to +10 dBm, because ISI closes its eye.

**Cross-check against [F16]:** the paper reports BER 1e-9 at -6 dBm. The model
needs -12.5, -15.1 or -16.4 dBm for an assumed ER of 3, 6 or 10 dB. **The model is
6.5–10.4 dB more optimistic than the reported result.** Likely reasons, none of
which I can confirm: unknown extinction ratio and modulation depth, the LED's
large-signal non-linearity, how "received power" was referenced, excess receiver
noise at 450 nm, and the different receiver variant (HSA-X-S vs HSPR-X-I).
Treat the absolute sensitivities with that gap in mind. The relative trends are
the useful part.

**Jitter** (PRBS15 × 6, 98 304 edges, fixed "golden" clock, threshold at mid-level):

| Quantity | Value |
|---|---|
| UI | 588.2 ps |
| RJ (dual-Dirac tail fit) | 4.25 ps |
| RJ predicted as sigma_v / slew rate | 4.49 ps |
| DJ(dd) | 15.4 ps |
| DDJ peak-peak from the noiseless waveform | 15.2 ps |
| TJ @ 1e-12 = DJ + 14.07·RJ | 75.2 ps (0.128 UI) |

![jitter](figures/fig06_jitter.png)

### 3. Maximum data rate and equalisation

Grid search from 0.1 to 10 Gb/s in 0.1 Gb/s steps, statistical BER, PRBS7 NRZ.
"≥10" means the rate grid ran out before the BER limit was hit. Full table:
`results/max_rate_nrz.csv` (also at -12 dBm).

| Operating point (-6 dBm) | no EQ, 1e-12 | no EQ, HD-FEC 3.8e-3 | CTLE, 1e-12 | 7-tap FFE, 1e-12 |
|---|---|---|---|---|
| LED A 833 MHz | 3.8 | 4.3 | 6.6 | ≥10 |
| LED A 542 MHz | 2.9 | 3.3 | 5.5 | 8.1 |
| LED A 300 MHz | 1.8 | 2.1 | 4.1 | 5.4 |
| LED B 397 MHz | 2.3 | 2.6 | 4.7 | 6.6 |
| LED B 197 MHz | 1.3 | 1.5 | 3.2 | 4.0 |

At -12 dBm, LED A 833 MHz manages 2.6 Gb/s (no EQ), 3.2 (CTLE) and 3.9 (FFE) at
1e-12. Equalisation helps much less once noise dominates. PAM4 with LED A at
-6 dBm reaches 4.0 Gb/s (no EQ) and 9.6 Gb/s (7-tap FFE) at 1e-12, with BER
estimated as SER/2.

![BER vs rate](figures/fig07_ber_vs_rate.png)

**Case study: 4.5 Gb/s NRZ, LED A 833 MHz, -6 dBm**

| | BER (statistical) | ISI-only eye height | eye height @1e-12 | eye width @1e-12 |
|---|---|---|---|---|
| no EQ | 2.2e-2 | closed (-1.6 mV) | closed | 0 UI |
| CTLE (zero 833 MHz, poles 3.33 / 6.66 GHz) | < 1e-18 (model value 1.7e-54) | 135.1 mV | 73.0 mV | 0.601 UI |
| 7-tap MMSE FFE | < 1e-18 (model value 6.0e-117) | 268.5 mV | 186.0 mV | 0.661 UI |

The FFE taps are [-0.124, 2.199, -1.368, 0.343, -0.062, 0.011, -0.002], with a noise
gain of 2.41× (applied to both noise sigmas before the BER is computed). BER values
this small are artefacts of extrapolating a Gaussian tail: they only say the model
is noise-limited far below the eye opening. They are not achievable or measurable
error rates, and real links are limited by effects this model leaves out (CDR,
non-Gaussian tails, crosstalk, non-linearity). The figures show them as "< 1e-18".

![EQ eyes](figures/fig08_equalization_eyes.png)

### 4. Measured S-parameter channel (HDMI cable)

`HDMICableSENoDeembedding.s4p` comes from the SignalIntegrity project. Its file
header reads "Measured using Teledyne LeCroy WavePulser LCRY4096E1". The project
is **GPL-3.0-or-later**, so the file is **not committed** here. It is fetched by
`scripts/fetch_channel.py` from pinned commit `a0cfb37` and checked against SHA-256
`26b57177…43dd2fa`. Port map: 1→4 and 2→3 thru, giving differential pairs (1,2) → (4,3).
I did not measure this cable myself.

| Quantity | Value |
|---|---|
| SDD21 -3 dB | 872 MHz |
| Insertion loss at 1.25 / 2.5 / 5 / 10 GHz | 3.9 / 6.2 / 13.3 / 28.0 dB |
| Step response 10–90 % | 1188 ps (delay 9.4 ns) |
| Electrical eye (ISI only, normalised) 2.5 / 5 / 10 Gb/s | 0.69 / 0.48 / 0.19 |
| …with 7-tap FFE | 0.97 / 0.95 / 0.85 |

The cable was placed between the driver and the LED A 833 MHz link, with its DC
loss normalised out. That lowers the link f3dB from 663 to 405 MHz. At 3 Gb/s the
BER goes from a model value of 1.5e-85 (error-free for any practical purpose) to
6.8e-6, and the ISI-only eye drops from 94.4 to 16.4 mV.
At these rates the electrical interconnect to the LED matters as much as the LED.

![channel](figures/fig10_sparam_channel.png)

### 5. Measurement practice: scope bias and repeatability

This section looks at LED A at 1.7 Gb/s, -6 dBm. The noisy link waveform is
simulated at 108.8 GS/s and then passed through an idealised real-time scope:
4th-order Bessel-Thomson bandwidth, sampling at fs with a random trigger phase,
ENOB modelled as Gaussian noise of FS/(2^ENOB·√12) with a 338 mV full scale, and
sin(x)/x reconstruction. Each "true" value is the same metric on the same
noise realisation before the scope. Values are the mean ± 1 sd of
(measured - true) over 10 seeds with 34 544 UI per record.

| Scope (fs 80 GS/s, no ADC noise) | eye height bias | RJ bias | TJ@1e-12 bias |
|---|---|---|---|
| 1 GHz | -74.3 ± 0.06 mV | -0.99 ± 0.19 ps | -8.0 ± 1.9 ps |
| 2 GHz | -24.0 ± 0.04 mV | -1.11 ± 0.14 ps | -13.9 ± 1.5 ps |
| 5 GHz | -4.78 ± 0.03 mV | -0.58 ± 0.09 ps | -7.4 ± 1.0 ps |
| 8 GHz | -1.82 ± 0.02 mV | -0.42 ± 0.09 ps | -5.2 ± 0.9 ps |
| 20 GHz | -0.47 ± 0.02 mV | -0.16 ± 0.06 ps | -1.9 ± 0.6 ps |

The true values are an eye height (μ±3σ) of 167.9 mV, RJ of 4.56 ps and TJ of
78.4 ps. A narrow scope adds ISI, which closes the eye. It also filters part of the
link noise, which lowers the apparent RJ. At 1 GHz, DJ is inflated (+5.9 ps).

| ENOB (8 GHz, 80 GS/s) | eye height bias | RJ bias | TJ@1e-12 bias |
|---|---|---|---|
| 3 | -31.8 mV | +18.2 ps | +257 ps |
| 4 | -10.4 mV | +6.8 ps | +96 ps |
| 5 | -4.1 mV | +2.2 ps | +30 ps |
| 6 | -2.4 mV | +0.13 ps | +3.0 ps |
| 8 | -1.9 mV | -0.44 ps | -5.2 ps |

ADC noise turns into apparent random jitter. Because TJ extrapolates RJ by about
14×, low ENOB inflates TJ heavily. Sample rate had little effect in this setup:
an 8 GHz scope at 10 GS/s gave an eye-height bias of -3.6 mV versus -1.8 mV at
80 GS/s.

**Rise-time rule check:** the root-sum-square rule
t_meas² ≈ t_true² + t_scope² predicts the measured rise time within 5.1 ps at
1 GHz scope bandwidth (621.7 measured vs 626.7 predicted, true 519.8 ps). Within
1.7 ps at 2 GHz and above, it can be used to correct the reading.

**Repeatability vs record length** (scope 8 GHz / 40 GS/s / ENOB 6, 20 seeds, std):

| UI acquired | edges | eye height std | RJ std | DJ std | TJ std |
|---|---|---|---|---|---|
| 2 159 | 1 088 | 0.32 mV | n/a | n/a | n/a |
| 8 636 | 4 352 | 0.18 mV | 0.46 ps | 1.75 ps | 4.71 ps |
| 34 544 | 17 408 | 0.09 mV | 0.19 ps | 0.75 ps | 1.96 ps |

With 1 088 edges there are too few samples in the tail window (F < 2 %,
≥ 20 samples) for a dual-Dirac fit. Every spread shrinks roughly as 1/sqrt(N).

![scope bias](figures/fig11_scope_bias.png)

## Tests and CI

`pytest` covers the DSP and maths against analytic results:

* First-order and two-pole f3dB (closed form), Bessel normalisation, noise
  bandwidth π/2·fc, single-pole rise time ln 9 / (2π fc).
* Parseval, unity-DC impulse response, all-pass delay.
* PRBS 7/9/11/15: period, balance (2^(k-1) ones), maximal length, run lengths,
  and the PRBS31 recursion.
* Q ↔ BER through erfc (Q = 7.034 → 1e-12), statistical BER vs closed form, and
  error counting inside a Clopper-Pearson interval.
* Dual-Dirac recovery of known RJ/DJ, the TJ formula, and RJ = sigma_v / slope.
* MMSE FFE inverting a known ISI channel.
* Simulated noise RMS vs analytic sigma, and the receiver noise vs the datasheet.
* Statistical noise sigma independent of the simulation sample rate, and the
  best-phase tie-break when the BER underflows.
* Ideal-scope transparency.
* scikit-rf mixed-mode conversion vs the closed-form SDD21.

CI (`.github/workflows/ci.yml`, ubuntu-24.04) runs ruff, pytest and
`scripts/run_all.py --quick`.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q
python scripts/fetch_channel.py      # optional: GPL-licensed measured channel, not redistributed
python scripts/run_all.py            # ~5 min; writes results/ and figures/
```

## Limitations

* **Simulation and analysis only — no optical hardware, no lab measurements.**
  The parameters are from the literature and a datasheet, not measured.
* The LED bandwidth data were digitized by eye from a published figure. [F16]
  measured E-O bandwidth with a 1.4 GHz photodiode, so the de-embedded LED
  bandwidth may be somewhat higher than the values used here. The model then
  cascades these values with the 1.4 GHz receiver again, so the receiver pole is
  partly counted twice and the link bandwidths are conservative.
* Small-signal, linear LED: no large-signal non-linearity, no
  current-dependent bandwidth during the swing, no thermal effects or droop.
* Single-pole receiver with white noise. The datasheet gives NEP at one
  frequency only.
* Extinction ratio and received power are assumptions, and absolute sensitivity
  is 6.5–10.4 dB more optimistic than [F16]'s measured point (see Section 2).
* Statistical BER assumes Gaussian noise and decisions on one sample per UI.
  There is no CDR (a golden clock is used), and the FFE is ideal, infinite
  precision and fitted with knowledge of the pattern. DFE is not implemented.
* The S-parameter channel uses an ideal mixed-mode termination (100 ohm
  differential) and is truncated at 20 GHz. No driver or LED impedance mismatch
  is modelled.
* The scope model is idealised: Bessel-Thomson response, Gaussian ENOB noise,
  and no trigger jitter unless set.

## Sources and licences

* **[F16]** R. X. G. Ferreira et al., "High Bandwidth GaN-Based Micro-LEDs for
  Multi-Gb/s Visible Light Communications," *IEEE Photonics Technology
  Letters* 28(19), 2023–2026, 2016. DOI: [10.1109/LPT.2016.2581318](https://doi.org/10.1109/LPT.2016.2581318).
  Open access under CC BY 3.0. Only numbers are used here (no figures reproduced).
* **[FEMTO]** FEMTO Messtechnik GmbH, *HSPR-X-I-1G4-SI Ultra High Speed
  Photoreceiver with Si-PIN Photodiode*, datasheet rev. R4, 06 May 2024
  (distributed by Laser Components). It is the successor of the HSA-X-S-1G4-SI
  receiver used in [F16].
* **Measured channel:** `HDMICableSENoDeembedding.s4p` from
  [SignalIntegrity](https://github.com/Nubis-Communications/SignalIntegrity)
  (© Teledyne LeCroy), GPL-3.0-or-later. It is downloaded by script with a checksum
  and not included in this repository.
* **scikit-rf** (BSD-3-Clause) is used to read Touchstone files.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): signal chain, key equations, design choices and where each result comes from.

## Licence

MIT, see `LICENSE`.
