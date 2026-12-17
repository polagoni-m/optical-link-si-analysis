"""Run every analysis, write results/*.json|csv and figures/*.png.

    python scripts/run_all.py            # full run (a few minutes)
    python scripts/run_all.py --quick    # CI smoke run, writes to results/smoke

All numbers in the README come from the files this script writes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from olsi import analysis as an  # noqa: E402
from olsi import eye  # noqa: E402
from olsi import filters as flt  # noqa: E402
from olsi import jitter as jit  # noqa: E402
from olsi.link import LinkConfig  # noqa: E402
from olsi.params import (  # noqa: E402
    ASSUMPTIONS,
    F16_OOK_POINT,
    LED_A,
    LED_B,
    RECEIVER,
    dbm_to_w,
    fit_power_law,
    input_noise_current_density,
    led_f3db_hz,
    tau_from_f3db,
)
from olsi.prbs import prbs  # noqa: E402
from olsi.scope import Scope  # noqa: E402

# categorical palette (fixed order): blue, orange, aqua, yellow, magenta, green
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)

P_RX_DBM = F16_OOK_POINT["p_rx_dbm"]  # -6 dBm, the [F16] OOK operating point


def jdump(obj):
    if isinstance(obj, dict):
        return {k: jdump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jdump(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jdump(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(f"{float(obj):.6g}")
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_json(path: Path, obj):
    path.write_text(json.dumps(jdump(obj), indent=2) + "\n")


def save_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def configs():
    """Operating points taken from the digitized [F16] data."""
    pts = [
        ("A", LED_A, 16.07),
        ("A", LED_A, 6.88),
        ("A", LED_A, 2.29),
        ("B", LED_B, 8.15),
        ("B", LED_B, 2.98),
    ]
    out = []
    for name, led, J in pts:
        f = led_f3db_hz(led, J)
        out.append(
            {
                "label": f"LED {name} @ {J:g} kA/cm2",
                "led": name,
                "J": J,
                "led_f3db_hz": f,
                "tau_ns": tau_from_f3db(f) * 1e9,
            }
        )
    return out


def eye_image(ax, v, sps, ref, ui_ps, title, vscale=1e3):
    h, xe, ye = eye.eye_histogram(v * vscale, sps, ref)
    ax.imshow(
        np.log1p(h),
        origin="lower",
        aspect="auto",
        cmap="Blues",
        extent=[xe[0] * ui_ps, xe[-1] * ui_ps, ye[0], ye[-1]],
    )
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("TIA output (mV)")
    ax.grid(False)


# ---------------------------------------------------------------------------
def section_bandwidth(out, fig_dir, res):
    led_rows = []
    fits = {}
    for led in (LED_A, LED_B):
        for J, f in zip(led["J_kA_cm2"], led["f3db_MHz"], strict=True):
            led_rows.append(
                {
                    "device": led["name"],
                    "J_kA_cm2": float(J),
                    "f3db_MHz": float(f),
                    "tau_eff_ns": tau_from_f3db(f * 1e6) * 1e9,
                }
            )
        J, f = led["J_kA_cm2"], led["f3db_MHz"]
        sel = J <= 11.5 if led is LED_A else J > 0  # LED A saturates above ~11.5
        a, b = fit_power_law(J[sel], f[sel])
        fits[led["name"]] = {"a_MHz": a, "b": b, "J_range": [float(J[sel][0]), float(J[sel][-1])]}
    save_csv(res / "led_bandwidth_digitized.csv", led_rows)

    rx = RECEIVER
    i_n = input_noise_current_density()
    nbw_model = np.pi / 2 * rx["f_high_hz"]
    noise_check = {
        "input_noise_current_pA_rtHz": i_n * 1e12,
        "nep_450nm_pW_rtHz": i_n / rx["responsivity_A_per_W_450nm"] * 1e12,
        "model_output_noise_mVrms_singlepole": i_n
        * rx["transimpedance_V_per_A"]
        * np.sqrt(nbw_model)
        * 1e3,
        "datasheet_output_noise_mVrms": rx["output_noise_Vrms"] * 1e3,
        "rx_rise_time_single_pole_ps": np.log(9) / (2 * np.pi * rx["f_high_hz"]) * 1e12,
        "rx_rise_time_datasheet_ps": rx["rise_time_s"] * 1e12,
    }

    chain = []
    for c in configs():
        cfg = LinkConfig(led_f3db_hz=c["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
        f3 = flt.f3db_numeric(cfg.h_signal(), 1e5, 50e9)
        cfg_ac = replace(cfg, include_ac_coupling=True)
        f3_ac = flt.f3db_numeric(cfg_ac.h_signal(), 1e7, 50e9)
        s0, s1 = cfg.sigma_levels(2)
        v0, v1 = cfg.voltage_levels()
        chain.append(
            {
                **c,
                "chain_f3db_MHz": f3 / 1e6,
                "chain_f3db_with_ac_MHz": f3_ac / 1e6,
                "sigma0_mV": s0 * 1e3,
                "sigma1_mV": s1 * 1e3,
                "swing_mV": (v1 - v0) * 1e3,
            }
        )
    cfg0 = LinkConfig(led_f3db_hz=LED_A["f3db_MHz"][-1] * 1e6, p_avg_w=dbm_to_w(P_RX_DBM))
    nbw = cfg0.noise_bw()
    i0, i1 = cfg0.current_levels()
    G = cfg0.transimpedance
    from olsi.params import Q_E

    budget = {
        "noise_bw_MHz": nbw / 1e6,
        "tia_mVrms": G * cfg0.in_density * np.sqrt(nbw) * 1e3,
        "shot_level1_mVrms": G * np.sqrt(2 * Q_E * i1 * nbw) * 1e3,
        "shot_level0_mVrms": G * np.sqrt(2 * Q_E * i0 * nbw) * 1e3,
        "photocurrent_uA": [i0 * 1e6, i1 * 1e6],
    }
    rin_rows = []
    for rin in (None, -150.0, -140.0, -130.0, -125.0):
        cc = replace(cfg0, rin_db_hz=rin)
        rin_rows.append(
            {
                "rin_db_hz": rin,
                "sigma1_mV": cc.sigma_levels(2)[1] * 1e3,
                "p_req_dbm_1e12_1p7G": an.required_power_dbm(cc, 1.7e9, 1e-12, -30, 10, 16),
            }
        )
    budget["rin_what_if"] = rin_rows
    out["bandwidth"] = {
        "power_law_fits": fits,
        "noise_budget": budget,
        "noise_check": noise_check,
        "chain": chain,
        "assumptions": ASSUMPTIONS,
        "p_rx_dbm": P_RX_DBM,
    }

    # Figure 1: LED bandwidth vs J
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, led in enumerate((LED_A, LED_B)):
        J, f = led["J_kA_cm2"], led["f3db_MHz"]
        ax[0].plot(
            J,
            f,
            "o",
            color=C[k],
            ms=6,
            label=f"{led['name']} ({led['equiv_diameter_um']:g} um), digitized",
        )
        fit = fits[led["name"]]
        Jf = np.linspace(*fit["J_range"], 50)
        ax[0].plot(
            Jf,
            fit["a_MHz"] * Jf ** fit["b"],
            "-",
            color=C[k],
            lw=1.5,
            label=f"fit f = {fit['a_MHz']:.0f} J^{fit['b']:.2f}",
        )
        ax[1].plot(J, tau_from_f3db(f * 1e6) * 1e9, "o-", color=C[k], ms=5, label=led["name"])
    ax[0].set_xlabel("current density J (kA/cm$^2$)")
    ax[0].set_ylabel("E-O -3 dB bandwidth (MHz)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Data: Ferreira et al. 2016 Fig. 3 (CC BY 3.0)", fontsize=8, color=INK2)
    ax[1].set_xlabel("current density J (kA/cm$^2$)")
    ax[1].set_ylabel("effective lifetime 1/(2 pi f3dB) (ns)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_led_bandwidth_vs_J.png")
    plt.close(fig)

    # Figure 2: chain magnitude response
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    f = np.logspace(6, 10.5, 600)
    for k, c in enumerate(chain):
        cfg = LinkConfig(led_f3db_hz=c["led_f3db_hz"], p_avg_w=1e-3)
        ax.semilogx(
            f,
            20 * np.log10(np.abs(cfg.h_signal()(f))),
            color=C[k],
            label=f"{c['label']}: f3dB {c['chain_f3db_MHz']:.0f} MHz",
        )
    ax.semilogx(
        f,
        20 * np.log10(np.abs(flt.single_pole(rx["f_high_hz"])(f))),
        "--",
        color=INK2,
        lw=1.2,
        label="receiver alone (1.4 GHz)",
    )
    ax.axhline(-3, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-30, 2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|H| (dB, E-O-E small signal)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_chain_response.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def section_time_domain(out, fig_dir, res, quick):
    rng = np.random.default_rng(2026)
    cA = configs()[0]
    cfg = LinkConfig(led_f3db_hz=cA["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
    baud = F16_OOK_POINT["rate_gbps"] * 1e9
    ui_ps = 1e12 / baud
    sps = 32
    td = {"config": cA["label"], "baud": baud, "p_rx_dbm": P_RX_DBM}

    # 1) pattern dependence PRBS7 / 15 / 31
    cB = configs()[4]
    cfgB = LinkConfig(led_f3db_hz=cB["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
    patB = {}
    for order in (7, 15) if quick else (7, 15, 31):
        bits = prbs(31, 1 << 16) if order == 31 else prbs(order)
        r = an.analyze_nrz(cfgB, 1.0e9, bits, 16)
        if order == 31:
            ib = int(np.argmin(r["bathtub"]))
            r["eye_height_isi"] = eye.eye_height_nrz(r["samples"][ib][256:], bits[256:], 0, 0)
        patB[f"PRBS{order}"] = {
            k: r[k]
            for k in ("ber", "eye_height_isi", "eye_height_at_target", "eye_width_at_target_ui")
        }
    td["pattern_dependence_slow_led"] = {"config": cB["label"], "rate_Gbps": 1.0, "results": patB}
    pat = {}
    eyes = {}
    for order in (7, 15) if quick else (7, 15, 31):
        if order == 31:
            bits = prbs(31, 1 << 16)
        else:
            bits = prbs(order)
        r = an.analyze_nrz(cfg, baud, bits, sps)
        if order == 31:  # drop the window wrap-around junction from the ISI-only metrics
            keep = slice(256, None)
            ib = int(np.argmin(r["bathtub"]))
            r["eye_height_isi"] = eye.eye_height_nrz(r["samples"][ib][keep], bits[keep], 0, 0)
        pat[f"PRBS{order}"] = {
            k: r[k]
            for k in (
                "ber",
                "eye_height_isi",
                "eye_height_at_target",
                "eye_width_at_target_ui",
                "best_phase_ui",
            )
        }
        reps = max(1, 20000 // len(bits))
        sim = cfg.simulate(np.tile(bits, reps).astype(float), baud, sps, rng)
        eyes[order] = (sim["v"], r["ref"])
        if order == 7:
            base7 = r
    td["pattern_dependence"] = pat

    fig, ax = plt.subplots(1, len(eyes), figsize=(3.3 * len(eyes), 3.0), sharey=True)
    for k, (order, (v, ref)) in enumerate(eyes.items()):
        eye_image(ax[k], v, sps, ref, ui_ps, f"PRBS{order}, {baud / 1e9:g} Gb/s NRZ")
    fig.suptitle(
        f"{cA['label']} (LED {cA['led_f3db_hz'] / 1e6:.0f} MHz) + 1.4 GHz receiver, "
        f"{P_RX_DBM:g} dBm, ER {ASSUMPTIONS['extinction_ratio_db']:g} dB (simulated)",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_eyes_prbs.png")
    plt.close(fig)

    # 2) bathtub
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ph = (np.arange(sps) - sps // 2) / sps
    ax.semilogy(ph, np.clip(base7["bathtub"], 1e-18, 1), color=C[0], label=f"{P_RX_DBM:g} dBm")
    for k, pd in enumerate((-9.0, -12.0)):
        r = an.analyze_nrz(replace(cfg, p_avg_w=dbm_to_w(pd)), baud, None, sps)
        ax.semilogy(ph, np.clip(r["bathtub"], 1e-18, 1), color=C[k + 1], label=f"{pd:g} dBm")
    ax.axhline(1e-12, color=INK2, ls=":", lw=0.8)
    ax.set_ylim(1e-18, 1)
    ax.set_xlabel("sampling phase (UI, 0 = pulse peak)")
    ax.set_ylabel("BER (statistical, optimum threshold)")
    ax.legend(fontsize=7, title="avg received power", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_bathtub.png")
    plt.close(fig)

    # 3) statistical BER vs direct error counting at lower powers
    count_rows = []
    targets = (1e-3, 1e-4) if quick else (1e-2, 1e-3, 1e-4, 1e-5)
    n_rep = 4 if quick else 40
    bits15 = prbs(15)
    for t in targets:
        pdbm = an.required_power_dbm(cfg, baud, t, lo=-35, hi=0, sps=16)  # PRBS7 search
        c2 = replace(cfg, p_avg_w=dbm_to_w(pdbm))
        r = an.analyze_nrz(c2, baud, bits15, 16)
        ib = int(np.argmin(r["bathtub"]))
        errs = 0
        n = 0
        qs = []
        for _ in range(n_rep):
            sim = c2.simulate(bits15.astype(float), baud, 16, rng)
            s = eye.phase_samples(sim["v"], 16, len(bits15), r["ref"])[ib]
            errs += eye.count_errors(s, bits15, r["threshold"])
            n += len(bits15)
            qs.append(eye.q_factor_from_samples(s, bits15))
        lo, hi = eye.clopper_pearson(errs, n)
        q = float(np.mean(qs))
        count_rows.append(
            {
                "p_rx_dbm": pdbm,
                "ber_statistical": r["ber"],
                "errors": errs,
                "bits": n,
                "ber_counted": errs / n,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "q_measured": q,
                "ber_from_q": float(eye.q_to_ber(q)),
            }
        )
    td["error_counting"] = count_rows
    save_csv(res / "ber_counting_vs_statistical.csv", count_rows)

    # BER vs power waterfall for every configuration at 1.7 Gb/s and 1 Gb/s
    fig, ax = plt.subplots(figsize=(6, 3.6))
    pw = np.arange(-20, 0.1, 1.0 if quick else 0.5)
    sens = []
    for k, c in enumerate(configs()):
        cc = LinkConfig(led_f3db_hz=c["led_f3db_hz"], p_avg_w=1e-3)
        bers = [an.analyze_nrz(replace(cc, p_avg_w=dbm_to_w(p)), baud, None, 16)["ber"] for p in pw]
        ax.semilogy(pw, np.clip(bers, 1e-18, 1), color=C[k], label=c["label"])
        sens.append(
            {
                "config": c["label"],
                "p_req_dbm_1e9_1p7G": an.required_power_dbm(cc, baud, 1e-9, -30, 10, 16),
                "p_req_dbm_1e12_1p7G": an.required_power_dbm(cc, baud, 1e-12, -30, 10, 16),
            }
        )
    ax.plot(
        [r["p_rx_dbm"] for r in count_rows],
        [max(r["ber_counted"], 1e-18) for r in count_rows],
        "D",
        color=INK,
        ms=6,
        label="error counting (PRBS15, LED A max)",
    )
    ax.axhline(1e-9, color=INK2, ls=":", lw=0.8)
    ax.set_ylim(1e-15, 0.5)
    ax.set_xlabel("average received optical power (dBm)")
    ax.set_ylabel("BER at 1.7 Gb/s NRZ")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_ber_vs_power.png")
    plt.close(fig)
    td["sensitivity"] = sens

    # Plausibility cross-check with the [F16] measured operating point
    er_check = []
    for er in (3.0, 6.0, 10.0):
        cc = replace(cfg, er_db=er)
        er_check.append(
            {"er_db": er, "p_req_dbm_ber1e9": an.required_power_dbm(cc, baud, 1e-9, -30, 10, 16)}
        )
    td["f16_crosscheck"] = {"reported": F16_OOK_POINT, "model_required_power": er_check}

    # 4) jitter: TIE, dual-Dirac on PRBS15 noisy waveform
    reps = 2 if quick else 6
    sim = cfg.simulate(np.tile(bits15, reps).astype(float), baud, sps, rng)
    v0, v1 = cfg.voltage_levels()
    mid = 0.5 * (v0 + v1)
    jt = an.jitter_from_waveform(sim["v"], mid, sim["fs"], 1 / baud)
    jt_clean = an.jitter_from_waveform(sim["v_clean"], mid, sim["fs"], 1 / baud)
    # analytic RJ estimate: sigma_v / slope at the crossing, averaged over edges
    dv = np.gradient(sim["v_clean"], 1 / sim["fs"])
    tc = jit.crossing_times(sim["v_clean"], mid, 1 / sim["fs"])
    slopes = np.abs(np.interp(tc, np.arange(len(dv)) / sim["fs"], dv))
    sig_mid = cfg.sigma_v(0.5 * sum(cfg.current_levels()), f_max=sim["fs"] / 2)
    rj_pred = float(np.sqrt(np.mean((sig_mid / slopes) ** 2)))
    td["jitter"] = {
        "edges": jt["n_edges"],
        "rj_ps": jt["rj"] * 1e12,
        "dj_dd_ps": jt["dj_dd"] * 1e12,
        "tj_1e12_ps": jt["tj_1e12"] * 1e12,
        "tie_rms_ps": jt["tie_rms"] * 1e12,
        "tie_pp_ps": jt["tie_pp"] * 1e12,
        "ddj_pp_noiseless_ps": jt_clean["tie_pp"] * 1e12,
        "rj_predicted_sigma_over_slope_ps": rj_pred * 1e12,
        "ui_ps": ui_ps,
    }
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(jt["tie"] * 1e12, bins=150, color=C[0], alpha=0.85, label="with noise")
    for k, x in enumerate((jt_clean["tie"].min(), jt_clean["tie"].max())):
        ax[0].axvline(
            x * 1e12, color=C[1], lw=1.5, label="noiseless TIE extremes (DDJ)" if k == 0 else None
        )
    ax[0].set_xlabel("TIE (ps)")
    ax[0].set_ylabel("edges")
    ax[0].legend(fontsize=7)
    e = np.sort(jt["tie"])
    F = (np.arange(1, len(e) + 1) - 0.5) / len(e)
    from scipy import stats

    ql = stats.norm.ppf(np.minimum(F, 1 - F) / 0.5)
    ax[1].plot(e * 1e12, ql, ".", ms=2, color=C[0], label="measured CDF on Q-scale")
    fit = jit.dual_dirac_fit(jt["tie"])
    zz = np.linspace(-5, 0, 20)
    ax[1].plot(
        (fit["mu_left"] + fit["rj_left"] * zz) * 1e12,
        zz,
        color=C[1],
        lw=1.5,
        label=f"dual-Dirac fit: RJ {fit['rj'] * 1e12:.2f} ps, DJ {fit['dj_dd'] * 1e12:.1f} ps",
    )
    ax[1].plot((fit["mu_right"] - fit["rj_right"] * zz) * 1e12, zz, color=C[1], lw=1.5)
    ax[1].set_ylim(-5, 0.5)
    ax[1].set_xlabel("TIE (ps)")
    ax[1].set_ylabel("Q (rho = 0.5)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_jitter.png")
    plt.close(fig)
    out["time_domain"] = td


# ---------------------------------------------------------------------------
def section_rates_and_eq(out, fig_dir, res, quick):
    step = 0.25e9 if quick else 0.1e9
    rates = np.arange(0.1e9, 10.0e9 + 1, step)
    rows = []
    curves = {}
    cfgs = configs()[:2] if quick else configs()
    powers = (P_RX_DBM,) if quick else (P_RX_DBM, -12.0)
    for c, pdbm in [(c, p) for p in powers for c in cfgs]:
        cfg = LinkConfig(led_f3db_hz=c["led_f3db_hz"], p_avg_w=dbm_to_w(pdbm))
        memo = {}

        def ber(r, mode, cfg=cfg, memo=memo):
            key = (r, mode)
            if key not in memo:
                if mode == "none":
                    memo[key] = an.analyze_nrz(cfg, r, None, 16)["ber"]
                elif mode == "ctle":
                    memo[key] = an.best_ctle(cfg, r, None, 16)[0]["ber"]
                else:
                    memo[key] = an.analyze_nrz_ffe(cfg, r, None, 16, phase_step=2)["ber"]
            return memo[key]

        for r in rates:  # full curves (for the figure) without EQ and with FFE
            ber(r, "none")
            ber(r, "ffe")
        row = {"config": c["label"], "p_rx_dbm": pdbm, "led_f3db_MHz": c["led_f3db_hz"] / 1e6}
        for mode in ("none", "ctle", "ffe"):
            for tgt, tag in ((1e-12, "1e-12"), (an.HD_FEC, "HD-FEC")):
                row[f"max_rate_Gbps_{mode}_{tag}"] = (
                    an.max_rate(lambda r, mode=mode: ber(r, mode), rates, tgt) / 1e9
                )
        rows.append(row)
        if pdbm != P_RX_DBM:
            continue
        curves[c["label"]] = {
            m: [(r, memo[(r, m)]) for r in rates if (r, m) in memo] for m in ("none", "ctle", "ffe")
        }
    save_csv(res / "max_rate_nrz.csv", rows)

    # PAM4 on the fastest configuration
    cA = configs()[0]
    cfgA = LinkConfig(led_f3db_hz=cA["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
    bauds = np.arange(0.1e9, 5.0e9 + 1, step)
    pam = {}
    for taps, tag in ((0, "none"), (7, "ffe")):
        for tgt, ttag in ((1e-12, "1e-12"), (an.HD_FEC, "HD-FEC")):
            pam[f"max_bitrate_Gbps_{tag}_{ttag}"] = (
                2
                * an.max_rate(
                    lambda b, taps=taps: an.analyze_pam4(cfgA, b, 16, taps)["ber_approx"],
                    bauds,
                    tgt,
                )
                / 1e9
            )
    out["max_rate"] = {
        "nrz": rows,
        "pam4_ledA_max": pam,
        "pam4_p_rx_dbm": P_RX_DBM,
        "rate_step_Gbps": step / 1e9,
    }

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, (lab, cv) in enumerate(curves.items()):
        for m, ls in (("none", "-"), ("ffe", "--")):
            if cv[m]:
                r, b = zip(*cv[m], strict=True)
                ax.semilogy(
                    np.array(r) / 1e9,
                    np.clip(b, 1e-18, 1),
                    ls,
                    color=C[k],
                    lw=1.6,
                    label=f"{lab} ({'no EQ' if m == 'none' else '7-tap FFE'})",
                )
    ax.axhline(1e-12, color=INK2, ls=":", lw=0.8)
    ax.axhline(an.HD_FEC, color=INK2, ls="-.", lw=0.8)
    ax.set_ylim(1e-18, 0.5)
    ax.set_xlabel("NRZ bit rate (Gb/s)")
    ax.set_ylabel(f"BER at {P_RX_DBM:g} dBm")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_ber_vs_rate.png")
    plt.close(fig)

    # Equalisation case study: LED A max at a rate where the plain eye fails
    rate = 4.5e9
    sps = 32
    base = an.analyze_nrz(cfgA, rate, prbs(7), sps)
    ctl, ctl_par = an.best_ctle(cfgA, rate, prbs(7), sps)
    ffe = an.analyze_nrz_ffe(cfgA, rate, prbs(7), sps, n_taps=7, n_pre=1, phase_step=1)
    eqtab = {}
    for name, r in (("none", base), ("ctle", ctl), ("ffe7", ffe)):
        eqtab[name] = {
            "ber": r["ber"],
            "eye_height_isi_mV": r["eye_height_isi"] * 1e3,
            "eye_height_1e12_mV": r["eye_height_at_target"] * 1e3,
            "eye_width_1e12_UI": r["eye_width_at_target_ui"],
        }
    eqtab["ctle"]["params"] = ctl_par
    eqtab["ffe7"]["taps"] = ffe["taps"]
    eqtab["ffe7"]["noise_gain"] = ffe["noise_gain"]
    out["equalization"] = {"rate_Gbps": rate / 1e9, "config": cA["label"], "results": eqtab}

    rng = np.random.default_rng(7)
    bits = np.tile(prbs(7), 120)
    simb = cfgA.simulate(bits.astype(float), rate, sps, rng)
    simc = replace(
        cfgA, eq=flt.ctle(ctl_par["fz_hz"], ctl_par["fp1_hz"], ctl_par["fp2_hz"])
    ).simulate(bits.astype(float), rate, sps, np.random.default_rng(7))
    from olsi import equalize as eqz

    vz = eqz.ffe_apply_waveform(simb["v"], np.array(ffe["taps"]), 1, sps)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), sharey=False)
    eye_image(ax[0], simb["v"], sps, base["ref"], 1e12 / rate, f"no EQ: BER {base['ber']:.1e}")
    eye_image(ax[1], simc["v"], sps, ctl["ref"], 1e12 / rate, f"CTLE: BER {ctl['ber']:.1e}")
    eye_image(ax[2], vz, sps, ffe["ref"], 1e12 / rate, f"7-tap FFE: BER {ffe['ber']:.1e}")
    fig.suptitle(
        f"{cA['label']}, {rate / 1e9:g} Gb/s NRZ PRBS7, {P_RX_DBM:g} dBm (simulated; "
        "BER = statistical)",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_equalization_eyes.png")
    plt.close(fig)

    # PAM4 eye at 2 GBd with FFE context
    p4 = an.analyze_pam4(cfgA, 1.5e9, sps)
    from olsi.prbs import pam4_levels, pam4_symbols

    sym = pam4_symbols(np.tile(prbs(7), 240))
    s4 = cfgA.simulate(pam4_levels(sym), 1.5e9, sps, np.random.default_rng(9))
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    eye_image(
        ax,
        s4["v"],
        sps,
        p4["ref"],
        1e12 / 1.5e9,
        f"PAM4 1.5 GBd (3 Gb/s), no EQ: BER~{p4['ber_approx']:.1e}",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_pam4_eye.png")
    plt.close(fig)
    out["pam4_example"] = {
        "baud": 1.5e9,
        "ber_approx": p4["ber_approx"],
        "eye_heights_isi_mV": [x * 1e3 for x in p4["eye_heights_isi"]],
    }


# ---------------------------------------------------------------------------
def section_sparam(out, fig_dir, res, quick):
    path = ROOT / "data" / "external" / "HDMICableSENoDeembedding.s4p"
    if not path.exists():
        out["sparam"] = {"skipped": "channel file not present; run scripts/fetch_channel.py"}
        print("  [sparam] skipped (file not fetched)")
        return
    from olsi import sparam

    f, sdd21, sdd11 = sparam.load_sdd21(path, (0, 1), (3, 2))
    ch = sparam.channel_response(f, sdd21)
    il = {
        f"{fq / 1e9:g}GHz": float(sparam.insertion_loss_db(f, sdd21, fq))
        for fq in (0.5e9, 0.85e9, 1.25e9, 2.5e9, 5e9, 10e9)
    }
    fs = 160e9
    n = 1 << 15
    step = np.cumsum(flt.impulse_response(ch, fs, n))
    t = np.arange(n) / fs
    k_end = int(150e-9 * fs)
    tr = flt.rise_time_10_90(step[:k_end], 1 / fs)
    delay = t[int(np.argmax(step >= 0.5 * step[k_end]))]
    f3 = flt.f3db_numeric(ch, 10e6, 19.9e9)

    # electrical-only eyes through the cable (ideal driver, no noise)
    elec = {}
    for rate in (2.5e9, 5e9, 10e9) if not quick else (5e9,):
        sps = 16
        bits = prbs(7)
        x = np.repeat(bits.astype(float), sps)
        y = flt.apply_freq_response(x, rate * sps, ch)
        pulse = flt.apply_freq_response(np.repeat(np.r_[1.0, np.zeros(255)], sps), rate * sps, ch)
        ref = int(np.argmax(pulse)) % len(y)
        S = eye.phase_samples(y, sps, len(bits), ref)
        ehs = [eye.eye_height_nrz(s, bits, 0, 0) for s in S]
        ib = int(np.argmax(ehs))
        from olsi import equalize as eqz

        w = eqz.ffe_fit(S[ib], bits.astype(float), 7, 1)
        z = eqz.ffe_apply_symbols(S[ib], w, 1)
        elec[f"{rate / 1e9:g}Gbps"] = {
            "eye_height_isi_norm": float(ehs[ib]),
            "eye_height_isi_norm_ffe7": eye.eye_height_nrz(z, bits, 0, 0),
            "il_at_nyquist_db": float(sparam.insertion_loss_db(f, sdd21, rate / 2)),
        }
    # in the optical link: cable between driver and LED
    cA = configs()[0]
    cfg = LinkConfig(led_f3db_hz=cA["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
    dc = abs(sdd21[0])  # normalise out the DC loss: the driver swing is set at the LED
    cfg_ch = replace(cfg, channel=lambda ff: ch(ff) / dc)
    link = {}
    for rate in (1.7e9, 3.0e9):
        a = an.analyze_nrz(cfg, rate, None, 16)
        b = an.analyze_nrz(cfg_ch, rate, None, 16)
        link[f"{rate / 1e9:g}Gbps"] = {
            "ber_no_cable": a["ber"],
            "ber_with_cable": b["ber"],
            "eh_isi_mV_no_cable": a["eye_height_isi"] * 1e3,
            "eh_isi_mV_with_cable": b["eye_height_isi"] * 1e3,
        }
    out["sparam"] = {
        "file": path.name,
        "sha256": sparam.sha256(path),
        "f_max_GHz": float(f[-1] / 1e9),
        "n_points": int(len(f)),
        "sdd21_f3db_MHz": f3 / 1e6,
        "insertion_loss_db": il,
        "step_rise_10_90_ps": tr * 1e12,
        "delay_50pct_ns": float(delay * 1e9),
        "electrical_eyes": elec,
        "optical_link_with_cable": link,
        "chain_f3db_with_cable_MHz": flt.f3db_numeric(cfg_ch.h_signal(), 1e7, 19.9e9) / 1e6,
    }
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(f / 1e9, 20 * np.log10(np.abs(sdd21)), color=C[0], label="SDD21")
    ax[0].plot(f / 1e9, 20 * np.log10(np.abs(sdd11)), color=C[1], lw=1.2, label="SDD11")
    ax[0].set_xlabel("frequency (GHz)")
    ax[0].set_ylabel("dB")
    ax[0].set_ylim(-60, 2)
    ax[0].legend(fontsize=7)
    ax[0].set_title(
        "Measured HDMI cable (SignalIntegrity example data, GPL-3.0+)", fontsize=7.5, color=INK2
    )
    k0 = int(max(delay - 1e-9, 0) * fs)
    ax[1].plot(
        (t[k0 : k0 + int(4e-9 * fs)] - t[k0]) * 1e9, step[k0 : k0 + int(4e-9 * fs)], color=C[0]
    )
    ax[1].set_xlabel(f"time (ns, offset {t[k0] * 1e9:.1f} ns)")
    ax[1].set_ylabel("differential step response")
    ax[1].set_title(f"10-90 % rise {tr * 1e12:.0f} ps", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_sparam_channel.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def section_scope(out, fig_dir, res, quick):
    """Bias of scope-measured eye/jitter vs the 'true' simulated waveform."""
    cA = configs()[0]
    cfg = LinkConfig(led_f3db_hz=cA["led_f3db_hz"], p_avg_w=dbm_to_w(P_RX_DBM))
    baud = 1.7e9
    sps = 64
    fs_sim = baud * sps
    m = 4 if quick else 16
    bits = np.tile(prbs(7), 17 * m)  # 17*127*m bits -> integer samples at k GS/s
    n_seeds = 3 if quick else 10
    v0, v1 = cfg.voltage_levels()
    fsv = 1.25 * (v1 - v0)  # signal fills ~80 % of the ADC range

    # deterministic rise time vs scope bandwidth (RSS rule check)
    n = 1 << 16
    stp = np.zeros(n)
    stp[n // 8 :] = 1.0
    link_step = flt.apply_freq_response(stp, fs_sim, cfg.h_signal())
    tr_link = flt.rise_time_10_90(link_step[n // 8 - 50 : n // 2], 1 / fs_sim)
    rise = []
    for bw in (1e9, 2e9, 3e9, 5e9, 8e9, 13e9, 20e9):
        sc_step = flt.apply_freq_response(stp, fs_sim, flt.bessel_thomson(bw))
        tr_sc = flt.rise_time_10_90(sc_step[n // 8 - 50 : n // 2], 1 / fs_sim)
        meas = flt.apply_freq_response(link_step, fs_sim, flt.bessel_thomson(bw))
        tr_m = flt.rise_time_10_90(meas[n // 8 - 50 : n // 2], 1 / fs_sim)
        rise.append(
            {
                "scope_bw_GHz": bw / 1e9,
                "tr_scope_ps": tr_sc * 1e12,
                "tr_true_ps": tr_link * 1e12,
                "tr_measured_ps": tr_m * 1e12,
                "tr_rss_prediction_ps": np.hypot(tr_link, tr_sc) * 1e12,
                "tr_corrected_ps": np.sqrt(max(tr_m**2 - tr_sc**2, 0)) * 1e12,
            }
        )
    save_csv(res / "scope_rise_time.csv", rise)

    def metrics(v, ref):
        e = an.scope_eye_metrics(v, bits, sps, ref)
        j = an.jitter_from_waveform(v, e["mid"], fs_sim, 1 / baud)
        return {
            "eh_mV": e["eye_height_3sigma"] * 1e3,
            "q": e["q"],
            "rj_ps": j["rj"] * 1e12,
            "dj_ps": j["dj_dd"] * 1e12,
            "tj_ps": j["tj_1e12"] * 1e12,
            "tie_rms_ps": j["tie_rms"] * 1e12,
        }

    pulse = cfg.pulse_response(baud, sps, 64)
    ref_true = eye.cursor_index(pulse)

    def run(scope: Scope, seeds):
        rows = []
        for sd in seeds:
            rng = np.random.default_rng(1000 + sd)
            sim = cfg.simulate(bits.astype(float), baud, sps, rng)
            tru = metrics(sim["v"], ref_true)
            if scope is None:
                rows.append({"true": tru, "meas": tru})
                continue
            vm = scope.acquire(sim["v"], fs_sim, rng)
            # the scope adds group delay: re-find the pulse peak through the scope
            pm = flt.apply_freq_response(pulse, fs_sim, flt.bessel_thomson(scope.bw_hz))
            rows.append({"true": tru, "meas": metrics(vm, eye.cursor_index(pm))})
        keys = rows[0]["true"].keys()
        agg = {}
        for k in keys:
            bias = np.array([r["meas"][k] - r["true"][k] for r in rows])
            meas = np.array([r["meas"][k] for r in rows])
            tru = np.array([r["true"][k] for r in rows])
            agg[k] = {
                "true_mean": tru.mean(),
                "meas_mean": meas.mean(),
                "meas_std": meas.std(ddof=1) if len(rows) > 1 else 0.0,
                "bias_mean": bias.mean(),
                "bias_std": bias.std(ddof=1) if len(rows) > 1 else 0.0,
            }
        return agg

    seeds = range(n_seeds)
    sweeps = {"bandwidth": [], "enob": [], "sample_rate": []}
    bws = (2e9, 5e9, 13e9) if quick else (1e9, 2e9, 3e9, 5e9, 8e9, 13e9, 20e9)
    for bw in bws:
        sweeps["bandwidth"].append(
            {"scope_bw_GHz": bw / 1e9, **run(Scope(bw, 80e9, None, fsv), seeds)}
        )
    for enob in (4, 6) if quick else (3, 4, 5, 6, 7, 8):
        sweeps["enob"].append({"enob": enob, **run(Scope(8e9, 80e9, enob, fsv), seeds)})
    for fsr in (10e9, 40e9) if quick else (10e9, 20e9, 40e9, 80e9):
        sweeps["sample_rate"].append(
            {"fs_GSps": fsr / 1e9, **run(Scope(8e9, fsr, None, fsv), seeds)}
        )

    # repeatability vs record length (a realistic default scope: 8 GHz, 40 GS/s, ENOB 6)
    rep = []
    if not quick:
        for mm in (1, 4, 16):
            bits_m = np.tile(prbs(7), 17 * mm)
            rows = []
            for sd in range(20):
                rng = np.random.default_rng(5000 + sd)
                sim = cfg.simulate(bits_m.astype(float), baud, sps, rng)
                vm = Scope(8e9, 40e9, 6, fsv).acquire(sim["v"], fs_sim, rng)
                pm = flt.apply_freq_response(pulse, fs_sim, flt.bessel_thomson(8e9))
                e = an.scope_eye_metrics(vm, bits_m, sps, eye.cursor_index(pm))
                j = an.jitter_from_waveform(vm, e["mid"], fs_sim, 1 / baud)
                rows.append(
                    [
                        e["eye_height_3sigma"] * 1e3,
                        j["rj"] * 1e12,
                        j["dj_dd"] * 1e12,
                        j["tj_1e12"] * 1e12,
                        j["n_edges"],
                    ]
                )
            a = np.array(rows, dtype=float)
            rep.append(
                {
                    "ui_acquired": len(bits_m),
                    "edges_mean": a[:, 4].mean(),
                    **{
                        f"{k}_mean": a[:, i].mean()
                        for i, k in enumerate(("eh_mV", "rj_ps", "dj_ps", "tj_ps"))
                    },
                    **{
                        f"{k}_std": a[:, i].std(ddof=1)
                        for i, k in enumerate(("eh_mV", "rj_ps", "dj_ps", "tj_ps"))
                    },
                }
            )
        save_csv(res / "repeatability_vs_record_length.csv", rep)

    out["scope"] = {
        "config": cA["label"],
        "baud": baud,
        "n_seeds": n_seeds,
        "ui_per_record": len(bits),
        "full_scale_mV": fsv * 1e3,
        "rise_time": rise,
        "sweeps": sweeps,
        "repeatability": rep,
    }

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    bwr = sweeps["bandwidth"]
    x = [r["scope_bw_GHz"] for r in bwr]
    for k, (key, lab) in enumerate(
        (("eh_mV", "eye height"), ("rj_ps", "RJ"), ("tj_ps", "TJ@1e-12"))
    ):
        tru = bwr[-1][key]["true_mean"]
        y = [100 * r[key]["bias_mean"] / tru for r in bwr]
        e = [100 * r[key]["bias_std"] / tru for r in bwr]
        ax[0].errorbar(x, y, yerr=e, fmt="o-", color=C[k], ms=5, lw=1.6, capsize=3, label=lab)
    ax[0].set_xscale("log")
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].set_xlabel("scope bandwidth (GHz), 80 GS/s, no ADC noise")
    ax[0].set_ylabel("measurement bias (% of true)")
    ax[0].legend(fontsize=7)
    er = sweeps["enob"]
    x = [r["enob"] for r in er]
    for k, (key, lab) in enumerate(
        (("eh_mV", "eye height"), ("rj_ps", "RJ"), ("tj_ps", "TJ@1e-12"))
    ):
        tru = er[-1][key]["true_mean"]
        ax[1].errorbar(
            x,
            [100 * r[key]["bias_mean"] / tru for r in er],
            yerr=[100 * r[key]["bias_std"] / tru for r in er],
            fmt="o-",
            color=C[k],
            ms=5,
            lw=1.6,
            capsize=3,
            label=lab,
        )
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_xlabel("ENOB (8 GHz, 80 GS/s)")
    ax[1].set_ylabel("measurement bias (% of true)")
    ax[1].legend(fontsize=7)
    x = [r["scope_bw_GHz"] for r in rise]
    ax[2].plot(x, [r["tr_measured_ps"] for r in rise], "o-", color=C[0], ms=5, label="measured")
    ax[2].plot(
        x, [r["tr_rss_prediction_ps"] for r in rise], "--", color=C[1], label="RSS prediction"
    )
    ax[2].axhline(rise[0]["tr_true_ps"], color=INK2, lw=0.8, ls=":", label="true")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("scope bandwidth (GHz)")
    ax[2].set_ylabel("10-90 % rise time (ps)")
    ax[2].legend(fontsize=7)
    fig.suptitle(
        f"Scope front-end bias, {cA['label']} at 1.7 Gb/s; mean +- 1 sd over "
        f"{n_seeds} seeds (simulated)",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig11_scope_bias.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast smoke run (CI)")
    args = ap.parse_args()
    res = ROOT / ("results/smoke" if args.quick else "results")
    fig_dir = res / "figures" if args.quick else ROOT / "figures"
    res.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "mode": "quick" if args.quick else "full",
        "note": "Simulation only - no optical hardware, no lab measurements.",
    }
    for name, fn in (
        ("bandwidth", lambda: section_bandwidth(out, fig_dir, res)),
        ("time_domain", lambda: section_time_domain(out, fig_dir, res, args.quick)),
        ("rates_eq", lambda: section_rates_and_eq(out, fig_dir, res, args.quick)),
        ("sparam", lambda: section_sparam(out, fig_dir, res, args.quick)),
        ("scope", lambda: section_scope(out, fig_dir, res, args.quick)),
    ):
        t0 = time.time()
        fn()
        print(f"[{name}] done in {time.time() - t0:.1f} s", flush=True)
    save_json(res / "summary.json", out)
    print(f"wrote {res / 'summary.json'}")


if __name__ == "__main__":
    main()
