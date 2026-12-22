# Design notes

These notes summarise the signal chain, the formulas the code implements, the main design choices and where each
headline number comes from. The full result tables, cited parameters and sources are in the
[README](../README.md).

## What it does

The repository is a Python model of a short-reach micro-LED optical link analysed the way a high-speed test
engineer would analyse a physical one: small-signal bandwidth, eye diagrams, jitter decomposition (dual-Dirac),
BER by a statistical method and by direct error counting, bathtub curves, maximum data rate, CTLE and FFE
equalisation, an S-parameter channel in front of the LED, and the bias that an oscilloscope front end adds to eye
and jitter readings. It is simulation and analysis only. The LED bandwidth comes from one published paper
(digitized by eye from a figure), the receiver from one datasheet, and the HDMI-cable S-parameters from a
GPL-licensed file measured by its authors, which is downloaded by script and not committed. Extinction ratio and
received power are assumptions; no optical link was built or measured for this work.

## How it works

```mermaid
flowchart LR
    P[params.py<br/>cited LED + receiver values] --> L
    PR[prbs.py<br/>PRBS7..31, PAM4, ZOH] --> L[link.py<br/>LinkConfig.simulate]
    SP[sparam.py<br/>SDD21 from .s4p] -. optional .-> L
    F[filters.py<br/>single pole, CTLE, Bessel-Thomson] --> L
    L -- noiseless samples + sigmas --> E[eye.py<br/>statistical BER, bathtub, eye height]
    L -- noisy waveform --> C[eye.py<br/>error counting, Clopper-Pearson]
    L -- noisy waveform --> J[jitter.py<br/>TIE, dual-Dirac, TJ]
    L --> EQ[equalize.py<br/>MMSE FFE, noise gain]
    L --> S[scope.py<br/>BW, sampling, ENOB, sin x/x]
    E & C & J & EQ & S --> A[analysis.py]
    A --> R[scripts/run_all.py]
    R --> OUT[results/summary.json<br/>results/*.csv<br/>figures/*.png]
```

Stages:

1. **Parameters.** [`olsi/params.py`](../olsi/params.py) holds every cited number, interpolates the LED -3 dB
   frequency at a given current density (`led_f3db_hz`, monotone PCHIP, no extrapolation), converts it to an
   effective carrier lifetime (`tau_from_f3db`) and fits the power law (`fit_power_law`).
2. **Patterns.** [`olsi/prbs.py`](../olsi/prbs.py) generates PRBS7/9/11/15/31 and PAM4 symbols and upsamples with a
   zero-order hold.
3. **Link.** [`olsi/link.py`](../olsi/link.py) (`LinkConfig`) cascades the optional electrical channel and the LED
   pole, maps the drive to photocurrent through the responsivity, applies the receiver response and adds
   level-dependent noise. The filters are in [`olsi/filters.py`](../olsi/filters.py); filtering is circular in the
   frequency domain, which is exact for whole PRBS periods.
4. **Analysis.** [`olsi/eye.py`](../olsi/eye.py) (statistical BER, bathtub, eye height and width, Q-factor, error
   counting), [`olsi/jitter.py`](../olsi/jitter.py) (crossing times, TIE, dual-Dirac fit, TJ),
   [`olsi/equalize.py`](../olsi/equalize.py) (MMSE FFE and its noise gain), [`olsi/scope.py`](../olsi/scope.py)
   (idealised real-time scope) and [`olsi/sparam.py`](../olsi/sparam.py) (Touchstone loading, mixed-mode SDD21),
   tied together by [`olsi/analysis.py`](../olsi/analysis.py).
5. **Experiments.** [`scripts/run_all.py`](../scripts/run_all.py) runs five sections (bandwidth, time domain, rates
   and equalisation, S-parameter channel, scope) with fixed seeds and writes
   [`results/summary.json`](../results/summary.json), five CSVs and eleven figures.
   [`scripts/fetch_channel.py`](../scripts/fetch_channel.py) downloads the cable file from a pinned commit and
   checks its SHA-256.

## Key equations

**LED and receiver poles** ([`olsi/filters.py`](../olsi/filters.py), `single_pole`; lifetime in
[`olsi/params.py`](../olsi/params.py), `tau_from_f3db`):

$$H_{led}(f) = \frac{1}{1 + jf/f_{led}}, \qquad f_{led} = \frac{1}{2\pi\tau}$$

$\tau$ is the effective differential carrier lifetime. The receiver uses the same single-pole form at 1.4 GHz.

**Bandwidth power law** ([`olsi/params.py`](../olsi/params.py), `fit_power_law`), a least-squares line in log-log
space:

$$f_{3dB} = a J^{b}$$

$J$ current density. The fitted exponent is compared with the $J^{0.5}$ expected when radiative recombination
dominates.

**Noise at the receiver output** ([`olsi/link.py`](../olsi/link.py), `current_noise_psd` and `sigma_v`):

$$S_i = i_n^2 + 2qI + \mathrm{RIN}\cdot I^2, \qquad \sigma_v = R_T\sqrt{S_i\, B_n}, \qquad i_n = \mathrm{NEP}_{760}\cdot \mathcal{R}_{760}$$

$S_i$ one-sided input current-noise PSD, $I$ photocurrent of the level, $q$ electron charge, RIN off by default,
$R_T$ transimpedance, $B_n$ the noise bandwidth of the receiver response (`filters.noise_bandwidth`), $i_n$ the
input noise density from the datasheet NEP (`params.input_noise_current_density`).

**Statistical BER** ([`olsi/eye.py`](../olsi/eye.py), `stat_ber_nrz`). For noiseless samples $s_k$ of every bit in a
periodic pattern (all ISI included) and a decision threshold $v_{th}$:

$$\mathrm{BER}(v_{th}) = \frac{1}{N}\left[\sum_{b_k = 1} Q\!\left(\frac{s_k - v_{th}}{\sigma_1}\right) + \sum_{b_k = 0} Q\!\left(\frac{v_{th} - s_k}{\sigma_0}\right)\right]$$

$Q$ is the Gaussian tail function. `bathtub_nrz` minimises this over the threshold at every sampling phase.

**Q-factor** ([`olsi/eye.py`](../olsi/eye.py), `q_factor_from_samples`, `q_to_ber`):

$$Q = \frac{\mu_1 - \mu_0}{\sigma_1 + \sigma_0}, \qquad \mathrm{BER} = \tfrac{1}{2}\,\mathrm{erfc}\!\left(\frac{Q}{\sqrt{2}}\right)$$

**Dual-Dirac jitter** ([`olsi/jitter.py`](../olsi/jitter.py), `dual_dirac_fit` and `total_jitter`). Each tail of the
TIE distribution is modelled as $\rho\,\mathcal{N}(\mu, \sigma)$; on the Q-scale $\Phi^{-1}(F/\rho)$ is linear in time,
so a straight-line fit to each tail gives $\mu_L, \sigma_L, \mu_R, \sigma_R$ and

$$RJ = \tfrac{1}{2}(\sigma_L + \sigma_R), \quad DJ_{dd} = \mu_R - \mu_L, \quad TJ(\mathrm{BER}) = DJ_{dd} + 2\,Q^{-1}\!\left(\frac{\mathrm{BER}}{2\rho_T}\right) RJ$$

with transition density $\rho_T = 0.5$; at BER $10^{-12}$ the multiplier $2Q^{-1}$ is the 14.07 used in the README.

**MMSE FFE** ([`olsi/equalize.py`](../olsi/equalize.py), `ffe_fit` and `noise_gain`). For the design matrix $X$ of
T-spaced samples, target symbols $d$ and noise autocorrelation $R_n$:

$$w = \left(\tfrac{1}{N}X^\top X + \sigma^2 R_n\right)^{-1}\tfrac{1}{N}X^\top d, \qquad G_{noise} = \sqrt{w^\top R_n w}$$

Both noise sigmas are multiplied by $G_{noise}$ before the BER is computed.

**Mixed-mode channel** ([`olsi/sparam.py`](../olsi/sparam.py), `sdd21_from_se`), for equal real reference
impedances:

$$S_{DD21} = \tfrac{1}{2}\left(S_{p^+i^+} - S_{p^+i^-} - S_{p^-i^+} + S_{p^-i^-}\right)$$

**Scope ADC noise** ([`olsi/scope.py`](../olsi/scope.py), `Scope.adc_sigma`):

$$\sigma_{ADC} = \frac{FS}{2^{ENOB}\sqrt{12}}$$

## Design choices

- **Statistical BER from noiseless samples rather than only Monte Carlo counting**, because it is exact for the
  linear-ISI plus Gaussian-noise model and reaches 1e-12 and below; error counting (40 seeds, 1.31 M bits per
  point) is kept as an independent check, and the statistical value falls inside every counted 95 % interval.
- **Noise sigma from the receiver's analogue noise bandwidth, not the simulation's Nyquist band**, so the result
  does not depend on samples per UI; `LinkConfig.simulate` rescales the time-domain noise to the same sigma.
- **Circular (FFT) filtering of whole PRBS periods** instead of time-domain convolution, because it is exact for a
  periodic pattern and needs no settling time.
- **A fixed "golden" clock instead of a CDR**, so the jitter numbers describe the waveform alone and the
  dual-Dirac fit can be checked against the RJ predicted from noise over slew rate.
- **Clopper-Pearson intervals on counted BER** rather than a normal approximation, because at the lowest point
  only 18 errors are counted.
- **The measured cable file is fetched, not committed**, because it is GPL-3.0-or-later; the script pins the
  upstream commit and checks the SHA-256.
- **An idealised scope with one element per bias source** (Bessel-Thomson bandwidth, sampling phase, ENOB noise,
  sin(x)/x), so each sweep isolates one effect against a "true" value from the same noise realisation.

## Limits and assumptions

- Simulation and analysis only: no optical link was built or measured. LED data were digitized by eye from a
  figure (±10 MHz, ±0.1 kA/cm²).
- The absolute sensitivity is 6.5-10.4 dB more optimistic than the paper's reported operating point; the
  relative trends are the useful part.
- Extinction ratio (6 dB) and received power (-6 dBm) are assumptions. Receiver noise is taken as white because
  the NEP is quoted at one frequency only.
- Single-pole, small-signal, linear LED: no large-signal non-linearity, thermal effects or droop. The paper's
  bandwidth was measured through a 1.4 GHz photodiode, so the receiver pole is partly counted twice.
- Gaussian noise, one decision sample per UI, no CDR, ideal infinite-precision FFE fitted with knowledge of the
  pattern, no DFE. Very small BER values (below 1e-18) are Gaussian-tail extrapolations, not achievable rates.
- The S-parameter channel uses an ideal 100 ohm differential termination, is truncated at 20 GHz and has no
  driver or LED impedance mismatch.
- The scope model has no trigger jitter unless set; repeatability uses 20 seeds per record length.

## Where the numbers come from

Everything is written by [`scripts/run_all.py`](../scripts/run_all.py) (deterministic, fixed seeds); the section
function is given in the middle column.

| Headline result | Producer | Output file |
|---|---|---|
| Power-law exponents b = 0.61 (LED A) / 0.60 (LED B) | `section_bandwidth` | [`results/summary.json`](../results/summary.json) (`bandwidth.power_law_fits`) |
| Digitized LED bandwidth points | `section_bandwidth` | [`results/led_bandwidth_digitized.csv`](../results/led_bandwidth_digitized.csv) |
| Receiver checks: rise 249.8 ps, output noise 2.27 mV rms | `section_bandwidth` | `summary.json` (`bandwidth.noise_check`) |
| Link f3dB 663 MHz (LED A 833 MHz + receiver) | `section_bandwidth` | `summary.json` (`bandwidth.chain`) |
| Eye height 181.1 mV and width 0.838 UI at 1e-12, 1.7 Gb/s | `section_time_domain` | `summary.json` (`time_domain.pattern_dependence`) |
| Statistical vs counted BER (4 power points) | `section_time_domain` | [`results/ber_counting_vs_statistical.csv`](../results/ber_counting_vs_statistical.csv) |
| Sensitivity -15.1 / -14.4 dBm (LED A 833 MHz, 1e-9 / 1e-12) | `section_time_domain` | `summary.json` (`time_domain.sensitivity`) |
| Gap to the paper, 6.5-10.4 dB | `section_time_domain` | `summary.json` (`time_domain.f16_crosscheck`) |
| RJ 4.25 ps, DJ 15.4 ps, TJ 75.2 ps | `section_time_domain` | `summary.json` (`time_domain.jitter`) |
| Max NRZ rate 3.8 Gb/s no EQ, 6.6 CTLE, ≥10 FFE (LED A, 1e-12) | `section_rates_and_eq` | [`results/max_rate_nrz.csv`](../results/max_rate_nrz.csv) |
| 4.5 Gb/s case: FFE eye 186.0 mV, noise gain 2.41 | `section_rates_and_eq` | `summary.json` (`equalization`) |
| Cable SDD21 -3 dB at 872 MHz; link f3dB 663 to 405 MHz | `section_sparam` | `summary.json` (`sparam`) |
| Rise-time root-sum-square check | `section_scope` | [`results/scope_rise_time.csv`](../results/scope_rise_time.csv) |
| Scope bandwidth and ENOB bias tables | `section_scope` | `summary.json` (`scope.sweeps`) |
| Repeatability vs record length | `section_scope` | [`results/repeatability_vs_record_length.csv`](../results/repeatability_vs_record_length.csv) |

The pytest suite in [`tests/`](../tests/) checks the DSP and maths against closed-form results (pole frequencies,
noise bandwidth, PRBS properties, Q to BER, dual-Dirac recovery, FFE inversion, SDD21); CI runs ruff, pytest and
`scripts/run_all.py --quick`.
