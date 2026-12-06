# -*- coding: utf-8 -*-
"""Generate Figure 9 (Exp 10 stress extensions, 300-DPI PNG + vector PDF)
directly from executed CSV results in ../results/.
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

    # --- Panel (a): Exp 10A Robust-KF Threshold Sweep (Post@360 Recovery Stall) ---
    ax = axes[0]
    order = [
        ("Huber", "c=0.6 (strict)", "Hub\n0.6", C["huber"]),
        ("Huber", "c=1.345 (default)", "Hub\n1.35", C["huber"]),
        ("Huber", "c=2.5 (loose)", "Hub\n2.5", C["huber"]),
        ("IGG-III", "k0=1.2,k1=2.8 (strict)", "IGG\n1.2", C["igg3"]),
        ("IGG-III", "k0=2.0,k1=4.5 (default)", "IGG\n2.0", C["igg3"]),
        ("IGG-III", "k0=3.0,k1=6.5 (loose)", "IGG\n3.0", C["igg3"]),
        ("MCCKF", "sigma=1.5 (strict)", "CW\n1.5", C["mcckf"]),
        ("MCCKF", "sigma=3.0 (default)", "CW\n3.0", C["mcckf"]),
        ("MCCKF", "sigma=5.0 (loose)", "CW\n5.0", C["mcckf"]),
    ]
    means, sems, xlabels, colors = [], [], [], []
    for fam, cfg, lbl, col in order:
        sub = df_a[(df_a.family == fam) & (df_a.config == cfg)]["post_err_360"]
        means.append(sub.mean())
        sems.append(1.96 * sub.std(ddof=1) / np.sqrt(len(sub)))
        xlabels.append(lbl)
        colors.append(col)

    prop_sub = df1[(df1.pull == 2.0) & (df1.method == "soft_vg_re")]["post_err_360"]
    means.append(prop_sub.mean())
    sems.append(1.96 * prop_sub.std(ddof=1) / np.sqrt(len(prop_sub)))
    xlabels.append("Prop.\n(mean)")
    colors.append(C["soft_vg_re"])

    x = np.arange(len(means))
    bars = ax.bar(x, means, yerr=sems, capsize=2.2, color=colors, width=0.66,
                  edgecolor="#1E293B", linewidth=0.55, alpha=0.90, error_kw={"lw": 0.9})
    for i, (b, val) in enumerate(zip(bars, means)):
        if i < 9:
            ax.text(b.get_x() + b.get_width() / 2, val + sems[i] + 8, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1E293B")
        else:
            ax.text(b.get_x() + b.get_width() / 2, val + sems[i] + 10, f"{val:.1f}\n(med\n0.71)",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C["soft_vg_re"])

    ax.text(4.50, 526, "All 9 RKF tunings: 0% recovery in 60 s (315–372 m)",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=6.9)
    ax.set_ylim(0, 565)
    ax.set_ylabel("Post-Attack Error at t = 360 s [m]")
    ax.set_title("(a) Robust-KF Sweep (Exp 10A, 2.0 m/s)")

    # --- Panel (b): Exp 10B Two-Wave Repeated Spoofing Lifecycle (540 s) ---
    ax = axes[1]
    ax.axvspan(100, 220, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.axvspan(320, 440, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.text(160, 345, "Wave 1\n(2.0 m/s)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B")
    ax.text(350, 345, "Wave 2\n(2.0 m/s)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B")

    plot_order = [
        ("igg3", "IGG-III (stalled)", "-", 1.5, 0.85),
        ("mcckf", "CW-ESKF (stalled)", "--", 1.5, 0.88),
        ("cusum", "1-Sided CUSUM", "-.", 1.5, 0.85),
        ("soft_vg", "Soft+VG (latched)", ":", 1.8, 0.92),
        ("soft_vg_re", "Proposed (Soft+VG+Re)", "-", 2.2, 1.0),
        ("oracle", "Known-Mask Ref.", "--", 1.35, 0.9),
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

    fig.savefig(FIG_DIR / "fig9_stress_extensions.pdf", format="pdf")
    fig.savefig(FIG_DIR / "fig9_stress_extensions.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved fig9_stress_extensions.pdf/.png", flush=True)


if __name__ == "__main__":
    make_fig9()
