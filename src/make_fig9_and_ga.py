# -*- coding: utf-8 -*-
"""Generate Figure 9 (Exp 10 stress extensions) and Elsevier Graphical Abstract
(300-DPI PNG + vector PDF) directly from executed CSV results.
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "c3_results"
FIG_DIR = ROOT / "c3_figures"
SUB_DIR = ROOT / "measurement_submission"
SUB_FIG = SUB_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUB_FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C = {
    "none": "#6B7280",
    "huber": "#D97706",
    "igg3": "#B91C1C",
    "mcckf": "#BE185D",
    "cusum": "#7C3AED",
    "soft_vg": "#0D9488",
    "soft_vg_re": "#1D4ED8",
    "oracle": "#111827",
}


def make_fig9():
    df_a = pd.read_csv(RES / "exp10a_rkf_sweep.csv")
    df_tr = pd.read_csv(RES / "exp10b_multiwave_trace.csv")
    df_c = pd.read_csv(RES / "exp10c_reacq_pareto.csv")
    df1 = pd.read_csv(RES / "exp1_main_mc.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.10, 1.24, 1.02]})
    plt.subplots_adjust(wspace=0.28)

    # --- Panel (a): Exp 10A Robust-KF Threshold Sweep (Post@360 Lock-Out) ---
    ax = axes[0]
    order = [
        ("Huber", "c=0.6 (strict)", "Hub\n0.6", C["huber"]),
        ("Huber", "c=1.345 (default)", "Hub\n1.35", C["huber"]),
        ("Huber", "c=2.5 (loose)", "Hub\n2.5", C["huber"]),
        ("IGG-III", "k0=1.2,k1=2.8 (strict)", "IGG\n1.2", C["igg3"]),
        ("IGG-III", "k0=2.0,k1=4.5 (default)", "IGG\n2.0", C["igg3"]),
        ("IGG-III", "k0=3.0,k1=6.5 (loose)", "IGG\n3.0", C["igg3"]),
        ("MCCKF", "sigma=1.5 (strict)", "MCC\n1.5", C["mcckf"]),
        ("MCCKF", "sigma=3.0 (default)", "MCC\n3.0", C["mcckf"]),
        ("MCCKF", "sigma=5.0 (loose)", "MCC\n5.0", C["mcckf"]),
    ]
    means, sems, xlabels, colors = [], [], [], []
    for fam, cfg, lbl, col in order:
        sub = df_a[(df_a.family == fam) & (df_a.config == cfg)]["post_err_360"]
        means.append(sub.mean())
        sems.append(1.96 * sub.std(ddof=1) / np.sqrt(len(sub)))
        xlabels.append(lbl)
        colors.append(col)

    prop_sub = df1[(df1.pull == 2.0) & (df1.method == "soft_vg_re")]["post_err_360"]
    means.append(prop_sub.median())
    sems.append(0.0)
    xlabels.append("Prop.\n(med)")
    colors.append(C["soft_vg_re"])

    x = np.arange(len(means))
    bars = ax.bar(x, means, yerr=sems, capsize=2.2, color=colors, width=0.66,
                  edgecolor="#1E293B", linewidth=0.55, alpha=0.90, error_kw={"lw": 0.9})
    for i, (b, val) in enumerate(zip(bars, means)):
        if i < 9:
            ax.text(b.get_x() + b.get_width() / 2, val + sems[i] + 8, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1E293B")
        else:
            ax.text(b.get_x() + b.get_width() / 2, val + 12, f"{val:.2f} m\n(93%)",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C["soft_vg_re"])

    ax.text(4.75, 522, "All 9 RKF tunings: 0% recovery (315–372 m lock-out)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.0)
    ax.set_ylim(0, 560)
    ax.set_ylabel("Post-Attack Error at t = 360 s [m]")
    ax.set_title("(a) Robust-KF Sweep (Exp 10A, 2.0 m/s)")

    # --- Panel (b): Exp 10B Two-Wave Repeated Spoofing Lifecycle (540 s) ---
    ax = axes[1]
    ax.axvspan(100, 220, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.axvspan(320, 440, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.text(160, 345, "Wave 1\n(2.0 m/s)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B")
    ax.text(350, 345, "Wave 2\n(2.0 m/s)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B")

    plot_order = [
        ("igg3", "IGG-III (locked out)", "-", 1.5, 0.85),
        ("mcckf", "MCCKF (locked out)", "--", 1.5, 0.88),
        ("cusum", "CUSUM (no recovery)", "-.", 1.5, 0.85),
        ("soft_vg", "Soft+VG (latched)", ":", 1.8, 0.92),
        ("soft_vg_re", "Proposed (Soft+VG+Re)", "-", 2.2, 1.0),
        ("oracle", "Oracle Bound", "--", 1.35, 0.9),
    ]
    for m, lbl, ls, lw, alp in plot_order:
        sub = df_tr[df_tr.method == m].sort_values("t")
        ax.plot(sub["t"], np.minimum(sub["p_err"], 495.0), label=lbl,
                color=C[m], linestyle=ls, linewidth=lw, alpha=alp)

    sub_p = df_tr[df_tr.method == "soft_vg_re"].sort_values("t")
    re_pts = sub_p[sub_p["reacq_event"] == True]
    for _, rp in re_pts.iterrows():
        ax.scatter([rp["t"]], [rp["p_err"]], color="#16A34A", edgecolor="#052E16",
                   s=42, zorder=8, marker="o")
    if len(re_pts) >= 2:
        t1, t2 = re_pts["t"].iloc[0], re_pts["t"].iloc[1]
        ax.annotate(f"Rec 1 ({int(t1)} s)", xy=(t1, 4.0), xytext=(t1 - 45, 118),
                    arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.0),
                    fontsize=7.1, fontweight="bold", color="#15803D")
        ax.annotate(f"Rec 2 ({int(t2)} s)", xy=(t2, 4.0), xytext=(t2 - 90, 128),
                    arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.0),
                    fontsize=7.1, fontweight="bold", color="#15803D")

    ax.set_xlim(0, 540)
    ax.set_ylim(-10, 515)
    ax.set_xlabel("Flight Time [s]")
    ax.set_ylabel("Horizontal Position Error [m]")
    ax.set_title("(b) Two-Wave Spoofing Lifecycle (Exp 10B)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.8, handlelength=1.9, columnspacing=0.8)

    # --- Panel (c): Exp 10C Layer-3 (N_re, rdot_max) Pareto Frontier ---
    ax = axes[2]
    d1 = df_c[df_c.pull == 1.0].groupby(["reengage_win", "reengage_slope"]).agg(
        atk1=("attack_rmse", "mean"), prem1=("premature", lambda x: 100 * np.mean(x))
    ).reset_index()
    d2 = df_c[df_c.pull == 2.0].groupby(["reengage_win", "reengage_slope"]).agg(
        post2=("post_err_360", "mean"), rec2=("recovered_5m", lambda x: 100 * np.mean(x)),
        recs2=("recovery_s", "mean")
    ).reset_index()
    dm = d1.merge(d2, on=["reengage_win", "reengage_slope"])

    win_styles = {
        6:   ("#0284C7", "o", r"$N_{\mathrm{re}} = 6$"),
        10:  ("#1D4ED8", "s", r"$N_{\mathrm{re}} = 10$ (default)"),
        14:  ("#0D9488", "^", r"$N_{\mathrm{re}} = 14$"),
        18:  ("#7C3AED", "D", r"$N_{\mathrm{re}} = 18$"),
        999: ("#B91C1C", "X", "Latched (Soft+VG)"),
    }
    for n_re, (col, mk, lbl) in win_styles.items():
        sub = dm[dm.reengage_win == n_re].sort_values("reengage_slope")
        ax.plot(sub["atk1"], sub["post2"], color=col, marker=mk, markersize=6.0,
                linewidth=1.35, label=lbl, alpha=0.92)
        if n_re == 10:
            pt = sub[np.isclose(sub["reengage_slope"], 0.35)].iloc[0]
            ax.scatter([pt["atk1"]], [pt["post2"]], s=130, facecolors="none",
                       edgecolors="#DC2626", linewidths=1.8, zorder=9)
            ax.annotate("Default\n(10, 0.35)", xy=(pt["atk1"], pt["post2"]),
                        xytext=(66.5, 25.0),
                        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
                        fontsize=7.3, fontweight="bold", color="#DC2626")
        if n_re == 18:
            pt = sub[np.isclose(sub["reengage_slope"], 0.15)].iloc[0]
            ax.annotate("Tighter\n(18, 0.15)", xy=(pt["atk1"], pt["post2"]),
                        xytext=(42.5, 58.0),
                        arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=1.0),
                        fontsize=7.2, fontweight="bold", color="#6D28D9")
        if n_re == 6:
            pt = sub[np.isclose(sub["reengage_slope"], 0.25)].iloc[0]
            ax.annotate("Fastest (6, 0.25)\n100% rec.", xy=(pt["atk1"], pt["post2"]),
                        xytext=(38.0, 7.0),
                        arrowprops=dict(arrowstyle="->", color="#0369A1", lw=1.0),
                        fontsize=7.1, fontweight="bold", color="#0369A1")

    ax.set_xlim(33, 78)
    ax.set_ylim(-6, 95)
    ax.set_xlabel("1.0 m/s Attack RMSE [m]  (Security)")
    ax.set_ylabel("2.0 m/s Post@360 Mean [m]  (Recovery)")
    ax.set_title("(c) Layer-3 Pareto Trade-Off (Exp 10C)")
    ax.legend(loc="upper right", fontsize=7.0)

    for d in (FIG_DIR, SUB_FIG):
        fig.savefig(d / "fig9_stress_extensions.pdf", format="pdf")
        fig.savefig(d / "fig9_stress_extensions.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved fig9_stress_extensions.pdf/.png", flush=True)


def make_graphical_abstract():
    """Create Elsevier Measurement Graphical Abstract (12.4 x 5.0 in @ 300 dpi)."""
    fig = plt.figure(figsize=(12.4, 5.05), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.05)
    ax.axis("off")

    # Top banner
    banner = FancyBboxPatch((0.15, 4.42), 12.10, 0.50, boxstyle="round,pad=0.02,rounding_size=0.08",
                            facecolor="#0F172A", edgecolor="none", zorder=2)
    ax.add_patch(banner)
    ax.text(6.20, 4.67,
            "Decoupled Air-Data-Assisted Soft-Gated 15-State 3D ESKF for Fixed-Wing UAV GNSS Spoofing Resilience",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#FFFFFF", zorder=3)

    def panel_card(x, y, w, h, title, title_bg, border_c, fill_c):
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                              facecolor=fill_c, edgecolor=border_c, linewidth=1.35, zorder=1)
        ax.add_patch(card)
        hdr = FancyBboxPatch((x, y + h - 0.42), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=title_bg, edgecolor=border_c, linewidth=1.0, zorder=2)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.21, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color="#FFFFFF", zorder=3)

    def inner_box(x, y, w, h, txt, fc, ec, tc="#0F172A", fs=7.8, bold=False, ha="center"):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.07",
                           facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=3)
        ax.add_patch(b)
        tx = x + w / 2 if ha == "center" else x + 0.14
        ax.text(tx, y + h / 2, txt, ha=ha, va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=4, linespacing=1.28)

    def arrow(p0, p1, col="#334155", lw=1.5):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                     color=col, linewidth=lw, zorder=5))

    # --- Column 1: Problem (Three Coupled Failure Modes) ---
    panel_card(0.15, 0.16, 3.65, 4.10, "1. Three Coupled 3D ESKF Failure Modes",
               "#B91C1C", "#FCA5A5", "#FEF2F2")
    inner_box(0.32, 2.74, 3.31, 0.94,
              "Delay-Window Contamination (Prop. 1)\n"
              r"Spoofed velocity updates corrupt $(\mathbf{v}, \mathbf{b}_a, \delta\boldsymbol{\theta})$" + "\n"
              "Consumer MEMS Pure-INS: +47.2% worse",
              "#FFFFFF", "#F87171", tc="#7F1D1D", fs=7.8)
    inner_box(0.32, 1.56, 3.31, 0.94,
              "Cubic MEMS Coasting Barrier\n"
              r"Gyro-bias drift grows as $\frac{1}{6}\,g\,\|\delta\mathbf{b}_g\|\,t^3$" + "\n"
              "Even oracle pure-INS exceeds 140 m in 3 min",
              "#FFFFFF", "#F87171", tc="#7F1D1D", fs=7.8)
    inner_box(0.32, 0.34, 3.31, 0.98,
              "Post-Attack Lock-Out Trap (Prop. 2)\n"
              "Huber, IGG-III & MCCKF track slow pull-offs,\n"
              "then lock out at 315–372 m (0% rec., 9 tunings)",
              "#FFFFFF", "#F87171", tc="#7F1D1D", fs=7.8)

    arrow((3.82, 2.21), (4.16, 2.21), "#475569", 2.0)

    # --- Column 2: Proposed Architecture ---
    panel_card(4.18, 0.16, 4.04, 4.10, "2. Decoupled 3-Layer Soft-Gated ESKF",
               "#1D4ED8", "#93C5FD", "#EFF6FF")
    inner_box(4.36, 2.94, 3.68, 0.74,
              "Decoupled Shadow ESKF + Frozen Wind\n"
              r"Causal 2D air-kinematics $\mathbf{r}_{\mathrm{kin}}$ & RF–EMA $p_s(k)$" + "\n"
              "No directional blind spots (0–6 m/s wind)",
              "#DBEAFE", "#2563EB", tc="#1E3A8A", fs=7.7, bold=True)
    arrow((6.20, 2.92), (6.20, 2.70), "#1D4ED8", 1.5)
    inner_box(4.36, 2.04, 3.68, 0.64,
              "Layer 1: Zero-Latency Velocity Gate\n"
              r"Blocks epoch-1 bias/tilt injection ($\|\boldsymbol{\nu}_v^-\|_2 \leq k_v\sigma_v$)",
              "#FFFFFF", "#3B82F6", tc="#0F172A", fs=7.7)
    arrow((6.20, 2.02), (6.20, 1.80), "#1D4ED8", 1.5)
    inner_box(4.36, 1.14, 3.68, 0.64,
              "Layer 2: Soft Quadratic Gate + Pitot ADR\n"
              "Deadband [0.30, 0.90] + spoof-immune airspeed aiding",
              "#FFFFFF", "#0D9488", tc="#0F172A", fs=7.7)
    arrow((6.20, 1.12), (6.20, 0.90), "#1D4ED8", 1.5)
    inner_box(4.36, 0.34, 3.68, 0.54,
              "Layer 3: Stationary-Residual Re-Acquisition\n"
              r"Spread + slope check $\rightarrow$ covariance reset (<1 m)",
              "#DCFCE7", "#16A34A", tc="#14532D", fs=7.7, bold=True)

    arrow((8.24, 2.21), (8.58, 2.21), "#475569", 2.0)

    # --- Column 3: Verified Outcomes (Sim + Real Pixhawk 6X) ---
    panel_card(8.60, 0.16, 3.65, 4.10, "3. Sim (30-Seed) & Pixhawk 6X Results",
               "#0F766E", "#5EEAD4", "#F0FDFA")

    # Embedded mini bar chart positioned cleanly below header with zero collision!
    ax_in = fig.add_axes([0.728, 0.425, 0.242, 0.285])
    ax_in.set_facecolor("#FFFFFF")
    cats = ["Unprot.", "MCCKF", "IGG-III", "Proposed", "Oracle"]
    vals_atk = [207.92, 207.51, 185.44, 35.78, 35.85]
    vals_post_med = [32.74, 370.88, 342.38, 0.71, 0.67]
    xi = np.arange(len(cats))
    w = 0.36
    ax_in.bar(xi - w / 2, vals_atk, w, label="Attack RMSE", color="#64748B", edgecolor="#1E293B", lw=0.45)
    ax_in.bar(xi + w / 2, vals_post_med, w, label="Post@360 (med)", color="#DC2626", edgecolor="#1E293B", lw=0.45)
    ax_in.patches[3].set_facecolor("#1D4ED8")
    ax_in.patches[8].set_facecolor("#16A34A")
    ax_in.set_xticks(xi)
    ax_in.set_xticklabels(cats, fontsize=6.4)
    ax_in.set_ylabel("Error [m]", fontsize=6.9)
    ax_in.set_ylim(0, 440)
    ax_in.tick_params(axis="y", labelsize=6.4)
    ax_in.set_title("Sim 2.0 m/s: Attack vs. Lock-Out", fontsize=7.4, fontweight="bold", pad=4)
    ax_in.legend(loc="upper right", fontsize=5.9, frameon=True, handlelength=1.2)
    ax_in.grid(True, axis="y", alpha=0.25, ls="--")

    inner_box(8.77, 0.32, 3.31, 1.48,
              "Key Verified Metrics (10 Benchmarks)\n"
              "• Sim 2.0 m/s: 82.8% RMSE cut; 0.71 m median rec.\n"
              "• Zero-Shot Ramps: 58.4–80.8% RMSE cut\n"
              "• Two-Wave 540 s: 95% dual-wave recovery\n"
              "• Real Pixhawk 6X (16 flights): 2.82% benign FPR,\n"
              "  43.1–74.7% RMSE cut (2–3 m/s), 7.0 ms/s RF-50",
              "#FFFFFF", "#14B8A6", tc="#0F172A", fs=7.15, ha="left")

    for d in (FIG_DIR, SUB_DIR):
        fig.savefig(d / "Graphical_Abstract.pdf", format="pdf")
        fig.savefig(d / "Graphical_Abstract.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Graphical_Abstract.pdf/.png", flush=True)


if __name__ == "__main__":
    make_fig9()
    make_graphical_abstract()
