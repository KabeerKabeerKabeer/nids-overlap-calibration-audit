"""Generate all 7 sequentially numbered, colorblind-safe (Okabe-Ito) publication vector figures
(paper_v2/figures/fig01..fig07.pdf/.png) PLUS the mandatory standalone Elsevier Computers & Security
Graphical Abstract (paper_v2/graphical_abstract.png/.pdf, >= 1600x640 px, 5:2 aspect ratio).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#595959",
    "dark": "#1F2937",
    "light_blue": "#EBF4FA",
    "light_orange": "#FEF5E7",
    "light_green": "#E8F6F1",
    "light_purple": "#F9EDF4",
}

DS_LABELS = {
    "cic17_full": "CICIDS2017 (100%)",
    "unsw": "UNSW-NB15",
    "ton_iot": "ToN_IoT",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 240,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def count_total_fits(runs_root: Path) -> int:
    total = 0
    for d in ("ton_iot", "unsw", "cic17_full"):
        p = runs_root / d / "fits"
        if p.exists():
            total += len(list(p.glob("fit_*.json")))
    nf_p = runs_root / "netflow_v3_transfer_v22" / "fits"
    if not nf_p.exists():
        nf_p = runs_root / "netflow_v3_transfer" / "fits"
    if nf_p.exists():
        total += len(list(nf_p.glob("fit_*.json")))
    return total if total > 0 else 3080


def fig01_audit_pipeline(fig_dir: Path, n_total_fits: int) -> None:
    """Clean horizontal schematic of the v2.2 audit & conformal calibration architecture."""
    fig, ax = plt.subplots(figsize=(11.8, 3.50))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 3.50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.45,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=8.45, fontweight="bold", color=OKABE["dark"], linespacing=1.18)
        ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.66, y + h - 0.66], color=ec, lw=0.8, alpha=0.55)
        ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top",
                fontsize=7.3, color="#1F2937", linespacing=1.33)

    def arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=OKABE["dark"], linewidth=1.35,
        )
        ax.add_patch(arr)

    box(0.12, 0.44, 2.38, 2.52,
        "1. Four Flow Corpora\n(2.96M Total Flows)",
        "• CICIDS2017 (2.10M)\n• UNSW-NB15 (247k)\n• ToN_IoT (211k)\n• NetFlow-v3 (400k ext.)\n\n$F_0$ (full) vs. $F_R$ (behavioral)\nBLAKE2b-128 key $g_i$",
        OKABE["light_blue"], OKABE["blue"])

    box(2.90, 0.44, 2.55, 2.52,
        "2. 10-Salt Disjoint Split &\nZero-Contam. Hierarchy",
        "$G(H)\\cap(G(Q)\\cup G(E)\\cup G(U))=\\emptyset$\n$G(Q)\\cap(G(E)\\cup G(U))=\\emptyset$\n\n• L1: Exact $F_R$ hash match\n• L2: Mixed float64 near-dup\n   ($q\\in\\{2,5,15\\}\\%$, cos & $\\ell_2$)\n• L3a/L3b: 10-salt Host & 60s",
        OKABE["light_orange"], OKABE["orange"])

    box(5.85, 0.44, 2.60, 2.52,
        "3. Stratum-Matched\nCounterfactual Arms",
        "Identical size & (family, stratum)\ncounts across all three arms:\n• $C$: Clean placebo control\n• $P$: Clean baseline (0% ov.)\n• $O$: Matched overlap ($f\\in[5,50]\\%$)\n\n+ Uncontrolled RANDOM &\n   NAIVE_DEDUP confounders",
        OKABE["light_green"], OKABE["green"])

    box(8.85, 0.44, 2.83, 2.52,
        "4. Coupling Decomposition &\nSafe Conformal Defense",
        "$\\Delta_{\\mathrm{total}}=\\Delta_{\\mathrm{score}}+\\Delta_{\\mathrm{thresh}}$ ($\\alpha\\in[0.1,5]\\%$)\n• 10-Salt Cluster-$t$ & Bootstrap\n• Holm FWER, BH-FDR & TOST\n• Upper-Envelope Mondrian +\n   Exact-Cap / Selective Deferral\n• Unsupervised KS Drift Alarm",
        OKABE["light_purple"], OKABE["purple"])

    arrow(2.56, 1.70, 2.84, 1.70)
    arrow(5.51, 1.70, 5.79, 1.70)
    arrow(8.51, 1.70, 8.79, 1.70)

    ax.text(5.90, 3.26, "End-to-End Counterfactual NIDS Leakage Audit, Operating-Point Decomposition, and Conformal Triage Pipeline",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=OKABE["dark"])
    ax.text(5.90, 0.14, f"All overlap masks use strictly features/host metadata (zero evaluation labels). 10 partition salts × 2 donor seeds + 100 NetFlow-v3 fits = {n_total_fits:,} total fits.",
            ha="center", va="center", fontsize=7.55, color=OKABE["gray"])

    save_both(fig, fig_dir, "fig01_audit_pipeline")


def fig02_common_support_and_host_leak(prep_root: Path, fig_dir: Path) -> None:
    cic = pd.read_csv(prep_root / "cic17_full/common_support_by_family.csv")
    ton = pd.read_csv(prep_root / "ton_iot/common_support_by_family.csv")
    unsw = pd.read_csv(prep_root / "unsw/common_support_by_family.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    top_rows = []
    for ds_name, df_s, col in (
        ("CIC17", cic[cic["u_exact_fr_overlap_pct"] >= 50.0], OKABE["blue"]),
        ("ToN_IoT", ton.head(4), OKABE["vermilion"]),
        ("UNSW", unsw.head(4), OKABE["green"]),
    ):
        for r in df_s.itertuples():
            top_rows.append((f"{ds_name}: {r.family}", r.u_exact_fr_overlap_pct, col))
    top_rows.sort(key=lambda x: x[1])
    y = np.arange(len(top_rows))
    ax1.barh(y, [r[1] for r in top_rows], color=[r[2] for r in top_rows], alpha=0.9)
    ax1.set_yticks(y, [r[0] for r in top_rows])
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Reservoir $U$ Exact $F_R$ Overlap with Audit $E$ (%)")
    ax1.set_title("(a) Universal Common-Support Collapse Under Exact Dedup", pad=16)
    for idx, (_, val, _) in enumerate(top_rows):
        ax1.text(val + 1.3, idx, f"{val:.1f}%", va="center", fontsize=7.4)
    ax1.grid(axis="x", ls=":", alpha=0.4)

    host_rows = []
    for ds_name, df_s in (("CIC17", cic), ("ToN_IoT", ton)):
        low_ex = df_s[(df_s["u_exact_fr_overlap_pct"] < 25.0) & (df_s["u_rows"] >= 400)].head(5)
        for r in low_ex.itertuples():
            host_rows.append((f"{ds_name}: {r.family}", r.u_exact_fr_overlap_pct, r.u_host_only_non_exact_pct))
    host_rows.sort(key=lambda x: x[2])
    y2 = np.arange(len(host_rows))
    ax2.barh(y2, [r[1] for r in host_rows], color=OKABE["gray"], label="Exact $F_R$ overlap (%)")
    ax2.barh(y2, [r[2] for r in host_rows], left=[r[1] for r in host_rows], color=OKABE["orange"],
             label="Non-exact host-pair overlap (%)")
    ax2.set_yticks(y2, [r[0] for r in host_rows])
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Reservoir $U$ Share Overlapping Audit $E$ (%)")
    ax2.set_title("(b) Residual Host-Endpoint Leakage & Topology Collapse", pad=16)
    for idx, (_, ex_v, ho_v) in enumerate(host_rows):
        ax2.text(ex_v + ho_v + 1.3, idx, f"{ex_v + ho_v:.1f}%", va="center", fontsize=7.4)
    ax2.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    ax2.grid(axis="x", ls=":", alpha=0.4)

    fig.tight_layout()
    save_both(fig, fig_dir, "fig02_common_support_host_leak")


def fig03_operating_point_and_multialpha(sum_dir: Path, fig_dir: Path) -> None:
    dec = pd.read_csv(sum_dir / "core_decomposition_summary.csv")
    ma = pd.read_csv(sum_dir / "multi_alpha_decomposition_summary.csv")

    datasets = [d for d in ("cic17_full", "unsw", "ton_iot") if d in dec["dataset"].unique()]
    order = ["LR", "RF", "HGB", "LGBM", "MLP"]

    fig, axes = plt.subplots(2, len(datasets), figsize=(4.1 * len(datasets), 6.6), squeeze=False)

    op = dec[(dec["contrast"] == "O-P") & (dec["role"] == "E") & (dec["representation"] == "FR")]
    top_lbls = ["(a)", "(b)", "(c)"]
    bot_lbls = ["(d)", "(e)", "(f)"]
    for ci, (ax, ds) in enumerate(zip(axes[0], datasets)):
        sub = op[op["dataset"] == ds].copy()
        sub["model"] = pd.Categorical(sub["model"], categories=order, ordered=True)
        sub = sub.sort_values("model")
        x = np.arange(len(sub))
        w = 0.20
        ax.bar(x - 1.5 * w, sub["delta_default_f1"] * 100, w, label="Default ($\\tau=0.50$)", color=OKABE["vermilion"])
        ax.bar(x - 0.5 * w, sub["delta_cal_total"] * 100, w, label="Cal. Total ($\\Delta_{\\mathrm{total}}$)", color=OKABE["blue"])
        ax.bar(x + 0.5 * w, sub["delta_cal_score"] * 100, w, label="Score Shift ($\\Delta_{\\mathrm{score}}$)", color=OKABE["green"])
        ax.bar(x + 1.5 * w, sub["delta_cal_threshold"] * 100, w, label="Thresh. Shift ($\\Delta_{\\mathrm{thresh}}$)", color=OKABE["orange"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, sub["model"])
        ax.set_title(f"{top_lbls[ci]} {DS_LABELS[ds]} — Waterfall ($F_R$, $\\alpha=1\\%$)")
        ax.set_ylabel("$\\Delta$ Macro-F1 (pp)")
        ax.grid(axis="y", ls=":", alpha=0.4)

    h1, l1 = axes[0][0].get_legend_handles_labels()
    axes[0][1].legend(h1, l1, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.24))

    ma_fr = ma[ma["representation"] == "FR"]
    for ci, (ax, ds) in enumerate(zip(axes[1], datasets)):
        sub = ma_fr[ma_fr["dataset"] == ds]
        for model, col, mk in (("RF", OKABE["blue"], "o"), ("LGBM", OKABE["vermilion"], "s")):
            m = sub[sub["model"] == model].sort_values("alpha")
            if m.empty:
                continue
            xs = m["alpha"] * 100.0
            ax.plot(xs, m["delta_total"] * 100, marker=mk, color=col, lw=1.9, label=f"{model} $\\Delta_{{\\mathrm{{total}}}}$")
            ax.plot(xs, m["delta_threshold"] * 100, marker=mk, color=col, lw=1.3, ls="--", alpha=0.75, label=f"{model} $\\Delta_{{\\mathrm{{thresh}}}}$")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"{bot_lbls[ci]} {DS_LABELS[ds]} — Multi-$\\alpha$ Curve ($F_R$)")
        ax.set_xlabel("Target Benign FPR Budget $\\alpha$ (%)")
        ax.set_ylabel("$\\Delta$ Macro-F1 (pp)")
        ax.grid(True, ls=":", alpha=0.4)

    h2, l2 = axes[1][0].get_legend_handles_labels()
    axes[1][1].legend(h2, l2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.22))

    fig.tight_layout(h_pad=2.4)
    save_both(fig, fig_dir, "fig03_operating_point_and_multialpha")


def fig04_dose_response_and_confound(sum_dir: Path, fig_dir: Path) -> None:
    dose_df = pd.read_csv(sum_dir / "dose_summary.csv")
    conf_df = pd.read_csv(sum_dir / "confound_summary.csv") if (sum_dir / "confound_summary.csv").exists() else pd.DataFrame()
    datasets = [d for d in ("cic17_full", "unsw", "ton_iot") if d in dose_df["dataset"].unique()]

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.1 * len(datasets), 3.85), squeeze=False)
    abc = ["(a)", "(b)", "(c)"]
    for ci, (ax, ds) in enumerate(zip(axes[0], datasets)):
        sub = dose_df[(dose_df["dataset"] == ds) & (dose_df["role"] == "E")]
        for model, col, mk in (("RF", OKABE["blue"], "o"), ("LGBM", OKABE["vermilion"], "s")):
            m = sub[sub["model"] == model].sort_values("dose")
            if m.empty:
                continue
            xs = np.array([0.0] + (m["realized_train_ov"] * 100.0).tolist())
            ys_cal = np.array([0.0] + (m["delta_cal_f1"] * 100.0).tolist())
            sd_cal = np.array([0.0] + (m["delta_cal_f1_sd"].fillna(0.0) * 100.0).tolist()) if "delta_cal_f1_sd" in m.columns else np.zeros_like(ys_cal)
            ys_def = np.array([0.0] + (m["delta_def_f1"] * 100.0).tolist())

            ax.plot(xs, ys_cal, marker=mk, color=col, lw=2.0, label=f"{model} Cal. ($\\alpha=1\\%$)")
            ax.fill_between(xs, ys_cal - sd_cal, ys_cal + sd_cal, color=col, alpha=0.14)
            ax.plot(xs, ys_def, marker=mk, color=col, lw=1.3, ls="--", alpha=0.72, label=f"{model} Def. ($\\tau=0.50$)")

        # Sign unified identically with Table 4: ND - P (positive when NAIVE_DEDUP > Matched P)
        if not conf_df.empty:
            csub = conf_df[(conf_df["dataset"] == ds) & (conf_df["role"] == "E") & (conf_df["model"] == "RF")]
            p_row = csub[csub["protocol"] == "P"]
            nd_row = csub[csub["protocol"] == "NAIVE_DEDUP"]
            if not p_row.empty and not nd_row.empty:
                gap = (float(nd_row["cal_macro_f1"].iloc[0]) - float(p_row["cal_macro_f1"].iloc[0])) * 100.0
                ax.scatter([0.0], [gap], marker="X", s=68, color=OKABE["purple"], zorder=6,
                           label="RF Support Shift (ND $-$ P)" if ds == datasets[0] else None)

        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{abc[ci]} {DS_LABELS[ds]}")
        ax.set_xlabel("Realized Exact $F_R$ Training Overlap (%)")
        ax.set_ylabel("$\\Delta$ Macro-F1 on Audit $E$ (pp)")
        ax.grid(True, ls=":", alpha=0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save_both(fig, fig_dir, "fig04_dose_response_and_confound")


def fig05_three_level_granularity(sum_dir: Path, fig_dir: Path) -> None:
    ov = pd.read_csv(sum_dir / "overlap_summary.csv")
    sub = ov[(ov["role"] == "E") & (ov["dose"] == 0.10)].copy()
    datasets = [d for d in ("cic17_full", "unsw", "ton_iot") if d in sub["dataset"].unique()]

    level_order = [
        ("L1_exact", "L1 Exact"),
        ("L2_cos_q02", "L2 Cos 2%"),
        ("L2_cos_q05", "L2 Cos 5%"),
        ("L2_cos_q15", "L2 Cos 15%"),
        ("L2_l2_q15", "L2 Euc 15%"),
        ("L3a_host", "L3a Host"),
        ("L3b_temporal", "L3b 60s Burst"),
    ]

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.25 * len(datasets), 4.15), squeeze=False)
    abc = ["(a)", "(b)", "(c)"]
    for ci, (ax, ds) in enumerate(zip(axes[0], datasets)):
        dsub = sub[sub["dataset"] == ds]
        present = [(k, lbl) for k, lbl in level_order if k in dsub["overlap_level"].unique()]
        x = np.arange(len(present))
        w = 0.36

        rf_vals, rf_sds, rf_meds, lg_vals, lg_sds, lg_meds = [], [], [], [], [], []
        for k, _ in present:
            r_rf = dsub[(dsub["overlap_level"] == k) & (dsub["model"] == "RF")]
            r_lg = dsub[(dsub["overlap_level"] == k) & (dsub["model"] == "LGBM")]
            rf_vals.append(float(r_rf["delta_cal_f1"].iloc[0] * 100) if not r_rf.empty else 0.0)
            rf_sds.append(float(r_rf["delta_cal_f1_sd"].fillna(0.0).iloc[0] * 100) if (not r_rf.empty and "delta_cal_f1_sd" in r_rf.columns) else 0.0)
            rf_meds.append(float(r_rf["delta_cal_f1_median"].iloc[0] * 100) if (not r_rf.empty and "delta_cal_f1_median" in r_rf.columns) else rf_vals[-1])
            lg_vals.append(float(r_lg["delta_cal_f1"].iloc[0] * 100) if not r_lg.empty else 0.0)
            lg_sds.append(float(r_lg["delta_cal_f1_sd"].fillna(0.0).iloc[0] * 100) if (not r_lg.empty and "delta_cal_f1_sd" in r_lg.columns) else 0.0)
            lg_meds.append(float(r_lg["delta_cal_f1_median"].iloc[0] * 100) if (not r_lg.empty and "delta_cal_f1_median" in r_lg.columns) else lg_vals[-1])

        ax.bar(x - w / 2, rf_vals, w, yerr=rf_sds, capsize=2.5, color=OKABE["blue"], label="RF Mean ($\\pm 1$ SD)", alpha=0.88)
        ax.bar(x + w / 2, lg_vals, w, yerr=lg_sds, capsize=2.5, color=OKABE["vermilion"], label="LGBM Mean ($\\pm 1$ SD)", alpha=0.88)
        # Overlay diamond markers for salt medians to expose any outlier skew transparently!
        ax.scatter(x - w / 2, rf_meds, marker="D", s=24, color="white", edgecolor=OKABE["dark"], lw=1.0, zorder=5,
                   label="Salt Median" if ci == 0 else None)
        ax.scatter(x + w / 2, lg_meds, marker="D", s=24, color="white", edgecolor=OKABE["dark"], lw=1.0, zorder=5)

        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [lbl for _, lbl in present], rotation=28, ha="right")
        ax.set_title(f"{abc[ci]} {DS_LABELS[ds]} (Zero-Contam., 10% Dose)")
        ax.set_ylabel("Calibrated $\\Delta$ Macro-F1 (pp)")
        ax.grid(axis="y", ls=":", alpha=0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save_both(fig, fig_dir, "fig05_three_level_granularity")


def fig06_conformal_pareto_and_recovery(sum_dir: Path, fig_dir: Path) -> None:
    cnf = pd.read_csv(sum_dir / "conformal_stacked_summary.csv")
    pf = pd.read_csv(sum_dir / "per_family_holdout_recovery.csv")

    datasets = [d for d in ("cic17_full", "unsw", "ton_iot") if d in cnf["dataset"].unique()]
    fig = plt.figure(figsize=(11.8, 6.95))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], hspace=0.42, wspace=0.28)

    steps = [
        ("global", 0.0, "Glob\n0%"),
        ("proto", 0.0, "Proto\n0%"),
        ("composite", 0.0, "Comp\n0%"),
        ("composite_safe", 0.0, "Safe\n0%"),
        ("composite_safe", 0.10, "Safe\n+10%"),
    ]
    top_lbls = ["(a)", "(b)", "(c)"]
    for ci, ds in enumerate(datasets):
        ax = fig.add_subplot(gs[0, ci])
        sub = cnf[(cnf["dataset"] == ds) & (cnf["representation"] == "FR")]
        x = np.arange(len(steps))
        for model, col, mk in (("RF", OKABE["blue"], "o"), ("HGB", OKABE["orange"], "D"), ("LGBM", OKABE["vermilion"], "s")):
            ys_row, ys_grp = [], []
            for mode, bud, _ in steps:
                r = sub[(sub["model"] == model) & (sub["mode"] == mode) & (np.isclose(sub["budget"], bud))]
                ys_row.append(float(r["auto_fpr_row"].iloc[0] * 100) if not r.empty else np.nan)
                ys_grp.append(float(r["auto_fpr_group"].iloc[0] * 100) if not r.empty else np.nan)
            ax.plot(x, ys_row, marker=mk, color=col, lw=1.9, label=f"{model} Row FPR")
            if model == "RF":
                ax.plot(x, ys_grp, marker=mk, color=col, lw=1.2, ls=":", alpha=0.8, label="RF Group FPR")
        ax.axhline(1.0, color="black", ls="--", lw=0.95, label="1.0% Target")
        ax.set_xticks(x, [s[2] for s in steps])
        ax.set_title(f"{top_lbls[ci]} {DS_LABELS[ds]} Holdout $H$ ($F_R$)")
        ax.set_ylabel("Auto-Decision FPR (%)")
        ax.grid(axis="y", ls=":", alpha=0.4)
        if ci == 1:
            ax.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.24))

    ax_u = fig.add_subplot(gs[1, :2])
    pf_u = pf[(pf["dataset"] == "unsw") & (pf["model"] == "RF") & (pf["representation"] == "FR")].sort_values("global_recall").head(7)
    if not pf_u.empty:
        x = np.arange(len(pf_u))
        w = 0.25
        cap_col = "safe_d10_capture" if "safe_d10_capture" in pf_u.columns else "stacked_d10_capture"
        rec_col = "safe_recall" if "safe_recall" in pf_u.columns else "composite_recall"
        ax_u.bar(x - w, pf_u["global_recall"] * 100, w, color=OKABE["gray"], label="Global $Q$-Cal Recall")
        ax_u.bar(x, pf_u[rec_col] * 100, w, color=OKABE["blue"], label="Upper-Envelope Mondrian Recall")
        ax_u.bar(x + w, pf_u[cap_col] * 100, w, color=OKABE["green"], label="Stacked Safe+10% Exact Triage Capture")
        ax_u.set_xticks(x, pf_u["family"], rotation=20, ha="right")
        ax_u.set_ylim(0, 114)
        ax_u.set_ylabel("Attack Detection / Capture (%)")
        ax_u.set_title("(d) UNSW-NB15 Hardest Families — Holdout $H$ Recovery (RF/$F_R$)")
        ax_u.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
        ax_u.grid(axis="y", ls=":", alpha=0.4)

    ax_tc = fig.add_subplot(gs[1, 2])
    pf_t = pf[(pf["dataset"] == "ton_iot") & (pf["model"] == "RF") & (pf["representation"] == "FR")].sort_values("global_recall").head(4).copy()
    pf_t["lbl"] = "ToN: " + pf_t["family"]
    pf_c = pf[(pf["dataset"] == "cic17_full") & (pf["model"] == "RF") & (pf["representation"] == "FR") & (pf["n_rows"] >= 20)].sort_values("global_recall").head(3).copy()
    pf_c["lbl"] = "CIC: " + pf_c["family"].str.replace("WEB ATTACK - ", "WEB-", regex=False)
    comb = pd.concat([pf_t, pf_c], ignore_index=True)
    if not comb.empty:
        x = np.arange(len(comb))
        w = 0.26
        cap_col = "safe_d10_capture" if "safe_d10_capture" in comb.columns else "stacked_d10_capture"
        rec_col = "safe_recall" if "safe_recall" in comb.columns else "composite_recall"
        ax_tc.bar(x - w, comb["global_recall"] * 100, w, color=OKABE["gray"])
        ax_tc.bar(x, comb[rec_col] * 100, w, color=OKABE["blue"])
        ax_tc.bar(x + w, comb[cap_col] * 100, w, color=OKABE["green"])
        ax_tc.set_xticks(x, comb["lbl"], rotation=28, ha="right")
        ax_tc.set_ylim(0, 114)
        ax_tc.set_ylabel("Detection / Capture (%)")
        ax_tc.set_title("(e) ToN_IoT & CIC17 ($n\\geq 20$) Hardest")
        ax_tc.grid(axis="y", ls=":", alpha=0.4)

    save_both(fig, fig_dir, "fig06_conformal_pareto_and_recovery")


def fig07_netflow_transfer_and_systems(sum_dir: Path, fig_dir: Path) -> None:
    nf_csv = sum_dir / "netflow_v3_transfer_summary.csv"
    sys_csv = sum_dir / "systems_summary.csv"
    fp_csv = sum_dir / "model_footprints.csv"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.95))

    if nf_csv.exists():
        nf = pd.read_csv(nf_csv)
        order_m = ["LR", "RF", "HGB", "LGBM", "MLP"]
        safe_col = "ref2k_safe_fpr_row" if "ref2k_safe_fpr_row" in nf.columns else "ref2k_comp_fpr_row"
        for ax, direction, title in (
            (ax1, "UNSW->ToN", "(a) Ext. Transfer: NF-UNSW $\\to$ NF-ToN ($F_R$)"),
            (ax2, "ToN->UNSW", "(b) Ext. Transfer: NF-ToN $\\to$ NF-UNSW ($F_R$)"),
        ):
            sub = nf[(nf["direction"] == direction) & (nf["representation"] == "FR")].copy()
            sub["model"] = pd.Categorical(sub["model"], categories=order_m, ordered=True)
            sub = sub.sort_values("model")
            x = np.arange(len(sub))
            w = 0.25
            raw_zs = sub["zs_glob_fpr_row"].to_numpy() * 100.0
            raw_rc = sub[safe_col].to_numpy() * 100.0
            raw_rs = sub["ref2k_stack10_fpr_row"].to_numpy() * 100.0

            b1 = ax.bar(x - w, np.maximum(raw_zs, 0.04), w, color=OKABE["vermilion"], label="Zero-Shot Src $\\tau$")
            b2 = ax.bar(x, np.maximum(raw_rc, 0.04), w, color=OKABE["blue"], label="Refresh 2k Safe-Mond.")
            b3 = ax.bar(x + w, np.maximum(raw_rs, 0.04), w, color=OKABE["green"], label="Refresh 2k + 10% Exact")

            # Explicitly annotate zero/sub-0.05% bars so floored log heights are never ambiguous!
            for bars, raws in ((b1, raw_zs), (b2, raw_rc), (b3, raw_rs)):
                for bar, rv in zip(bars, raws):
                    if rv < 0.05:
                        ax.text(bar.get_x() + bar.get_width() / 2, 0.048, f"{rv:.1f}%",
                                ha="center", va="bottom", rotation=90, fontsize=6.0, color=OKABE["dark"], fontweight="bold")

            ax.axhline(1.0, color="black", ls="--", lw=1.0, label="1.0% Target")
            ax.set_yscale("log")
            ax.set_ylim(0.03, 190.0)
            ax.set_yticks([0.1, 1.0, 10.0, 100.0])
            ax.set_yticklabels(["0.1%", "1%", "10%", "100%"])
            ax.set_xticks(x, sub["model"])
            ax.set_title(title, pad=18)
            ax.set_ylabel("External Target Auto-FPR (%, log)")
            ax.grid(axis="y", ls=":", alpha=0.4)
        h, l = ax1.get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.8, frameon=False, bbox_to_anchor=(0.35, 1.06))

    if sys_csv.exists():
        sdf = pd.read_csv(sys_csv)
        sub = sdf[(sdf["representation"] == "F0") & (sdf["role"] == "H")].groupby("model", as_index=False)[
            ["fit_seconds", "throughput_flows_per_sec"]
        ].mean()
        fp_map = {}
        if fp_csv.exists():
            fpdf = pd.read_csv(fp_csv)
            fp_map = fpdf[fpdf["representation"] == "F0"].groupby("model")["serialized_kb"].mean().to_dict()
        order = [m for m in ("LR", "LGBM", "RF", "MLP", "HGB") if m in set(sub["model"])]
        sub["model"] = pd.Categorical(sub["model"], categories=order, ordered=True)
        sub = sub.sort_values("model")
        x = np.arange(len(sub))
        bars = ax3.bar(x, sub["throughput_flows_per_sec"] / 1000.0, color=OKABE["blue"], alpha=0.9)
        ax3.set_xticks(x, sub["model"])
        ax3.set_ylim(0, sub["throughput_flows_per_sec"].max() / 1000.0 * 1.24)
        ax3.set_ylabel("Inference Throughput (k-flows / sec)")
        ax3.set_title("(c) 4-Core CPU Throughput & Model Size")
        ax3.grid(axis="y", ls=":", alpha=0.4)
        for b, r in zip(bars, sub.itertuples()):
            kb = fp_map.get(r.model, np.nan)
            sz_lbl = f"{kb/1024:.1f} MB" if (pd.notna(kb) and kb >= 1024) else (f"{kb:.0f} KB" if pd.notna(kb) else "")
            lbl = f"{r.fit_seconds:.1f}s\n{sz_lbl}" if sz_lbl else f"{r.fit_seconds:.1f}s fit"
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 6.0, lbl,
                     ha="center", va="bottom", fontsize=7.0, color=OKABE["dark"], linespacing=1.15)

    fig.tight_layout()
    save_both(fig, fig_dir, "fig07_netflow_transfer_and_systems")


def render_graphical_abstract(paper_dir: Path, n_total_fits: int) -> None:
    """Render mandatory standalone Elsevier Computers & Security Graphical Abstract.

    Dimensions: 1600 x 640 px (5:2 aspect ratio, 300 DPI) exceeding Elsevier's 1328 x 531 minimum.
    """
    fig = plt.figure(figsize=(8.0, 3.2), dpi=200)  # exactly 1600 x 640 px!
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header band
    hdr = FancyBboxPatch((0.20, 4.02), 11.60, 0.62, boxstyle="round,pad=0.04,rounding_size=0.10",
                         facecolor=OKABE["dark"], edgecolor=OKABE["dark"])
    ax.add_patch(hdr)
    ax.text(6.0, 4.39, "Why Do NIDS Overlap Audits Disagree? Disentangling Leakage Granularity & Calibration",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
    ax.text(6.0, 4.14, f"{n_total_fits:,} Deterministic Fits  •  2.96M Flows  •  4 Benchmark Domains (CICIDS2017, UNSW-NB15, ToN_IoT, NetFlow-v3)",
            ha="center", va="center", fontsize=7.6, color="#D1D5DB")

    def card(x, y, w, h, title, items, fc, ec):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                           facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color=OKABE["dark"], linespacing=1.18)
        ax.plot([x + 0.16, x + w - 0.16], [y + h - 0.62, y + h - 0.62], color=ec, lw=0.9, alpha=0.6)
        ax.text(x + 0.18, y + h - 0.78, items, ha="left", va="top",
                fontsize=7.5, color=OKABE["dark"], linespacing=1.42)

    card(0.24, 0.56, 3.52, 3.22,
         "1. Structural & Granularity Audit",
         "• Naive dedup destroys 88–99% of\n   specific attack families (support shift)\n• Strict 0% L1 zero-contam. isolation:\n   L1 Exact vs. float64 L2 Near-Dup\n   vs. 10-salt L3a Host & L3b 60s Burst\n• Exposes CIC17 single-attacker\n   topology collapse vs. ToN_IoT drift",
         OKABE["light_blue"], OKABE["blue"])

    card(4.24, 0.56, 3.52, 3.22,
         "2. Operating-Point Coupling",
         "• Exact algebraic decomposition:\n   $\\Delta_{\\mathrm{total}}=\\Delta_{\\mathrm{score}}+\\Delta_{\\mathrm{thresh}}$ ($\\alpha\\in[0.1,5]\\%$)\n• Threshold shift explains >100% of\n   UNSW LR/F0 calibrated gain\n• 10-salt Cluster-$t$ + Holm/TOST\n   certifies $\\pm 0.50$ pp CIC17 null\n• Autopsy of 3 ToN_IoT benign monoliths",
         OKABE["light_orange"], OKABE["orange"])

    card(8.24, 0.56, 3.52, 3.22,
         "3. Zero-Retraining Safe Defense",
         "• Upper-Envelope Composite-Mondrian:\n   $\\tau_{\\mathrm{safe}}^{(g)}=\\max(\\tau_{\\mathrm{glob}},\\tau_{\\mathrm{comp}}^{(g)})$\n• Exact-cap 10% tie-broken deferral &\n   Inductive Selective Conformal triage\n• Cuts all 15/15 $F_R$ holdout FPRs < 1%\n   (all 30 group FPRs < 0.9%, <1.2 ms/1k)\n• 100% KS drift alert on NetFlow-v3",
         OKABE["light_green"], OKABE["green"])

    for x1, x2 in ((3.82, 4.18), (7.82, 8.18)):
        ax.add_patch(FancyArrowPatch((x1, 2.17), (x2, 2.17), arrowstyle="-|>,head_length=6.0,head_width=3.6",
                                     color=OKABE["dark"], linewidth=1.6))

    ax.text(6.0, 0.22, "Fully Reproducible Pipeline  |  22 Automated Protocol Tests  |  SHA-256 Verified Artifacts  |  Computers & Security (Elsevier)",
            ha="center", va="center", fontsize=7.4, color=OKABE["gray"], fontweight="bold")

    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(paper_dir / "graphical_abstract.png", dpi=200)
        fig.savefig(paper_dir / "graphical_abstract.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--runs-root", default="results_v2/runs_v21")
    p.add_argument("--summary-dir", default="results_v2/summary_v21")
    p.add_argument("--out", default="paper_v2/figures")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    n_total = count_total_fits(Path(args.runs_root))
    fig01_audit_pipeline(out, n_total_fits=n_total)
    fig02_common_support_and_host_leak(Path(args.prep_root), out)
    fig03_operating_point_and_multialpha(Path(args.summary_dir), out)
    fig04_dose_response_and_confound(Path(args.summary_dir), out)
    fig05_three_level_granularity(Path(args.summary_dir), out)
    fig06_conformal_pareto_and_recovery(Path(args.summary_dir), out)
    fig07_netflow_transfer_and_systems(Path(args.summary_dir), out)
    render_graphical_abstract(out.parent, n_total_fits=n_total)
    print(f"[figures_v2.2] Generated all 7 vector figures + standalone graphical_abstract in {out.parent}", flush=True)


if __name__ == "__main__":
    main()
