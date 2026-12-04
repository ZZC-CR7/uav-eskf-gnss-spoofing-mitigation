# -*- coding: utf-8 -*-
"""Generate Figures 1-8 (300-DPI PNG + vector PDF) for the Aerospace Systems
(Springer Nature) manuscript directly from executed CSV outputs in ../results/.
"""
import pathlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean Elsevier / IEEE publication styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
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

# Colorblind-safe Okabe-Ito + refined accents
C = {
    "none":        "#6B7280",  # slate gray
    "nis":         "#9CA3AF",  # light gray
    "huber":       "#D97706",  # amber
    "igg3":        "#B91C1C",  # deep crimson
    "mcckf":       "#BE185D",  # magenta-rose (CW-ESKF)
    "fp_mckf_3.0": "#831843",  # dark burgundy (FP-MCKF, Chen et al. 2017)
    "cusum":       "#7C3AED",  # violet
    "hard_novg":   "#EA580C",  # vivid orange
    "hard_vg":     "#0284C7",  # sky blue
    "soft_vg":     "#0D9488",  # teal
    "soft_vg_re":  "#1D4ED8",  # royal blue (proposed full)
    "oracle":      "#111827",  # near-black dashed
}

LABELS = {
    "none":        "Unprotected",
    "nis":         "MA-NIS",
    "huber":       "Huber RKF",
    "igg3":        "IGG-III RKF",
    "mcckf":       "CW-ESKF",
    "fp_mckf_3.0": "FP-MCKF (Chen '17)",
    "cusum":       "1-Sided CUSUM",
    "hard_novg":   "Hard (no VG)",
    "hard_vg":     "Hard + VG",
    "soft_vg":     "Soft + VG",
    "soft_vg_re":  "Proposed (Soft+VG+Re)",
    "oracle":      "Known-Mask Ref.",
}


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf/.png", flush=True)


# =============================================================================
# Fig. 1: System Architecture Vector Schematic (Clean Orthogonal Manhattan Routing)
# =============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.35, fs=8.1, bold=False, tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.09",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=5,
                linespacing=1.24)

    def ortho_arrow(pts, color="#334155", ls="-", lw=1.45, label=None, lpos=None, lcol=None):
        """Draw a clean orthogonal polyline ending in an arrowhead (never crosses boxes)."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, linestyle=ls, linewidth=lw,
                    solid_joinstyle="round", zorder=3)
        a = FancyArrowPatch(pts[-2], pts[-1],
                            arrowstyle="-|>,head_length=5.5,head_width=3.2",
                            color=color, linestyle=ls, linewidth=lw, zorder=6)
        ax.add_patch(a)
        if label and lpos:
            ax.text(lpos[0], lpos[1], label, fontsize=8.0, fontweight="bold",
                    color=lcol or color, ha="center", va="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88))

    # --- Zone backgrounds (generous horizontal routing corridor at y = 2.85..3.35!) ---
    z_top = FancyBboxPatch((2.40, 3.55), 9.15, 2.02, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(z_top)
    ax.text(2.56, 5.38, "Decoupled Shadow Monitoring Loop (Never Corrupted by Mitigation Latch)",
            fontsize=8.6, fontweight="bold", color="#1E40AF", va="center", zorder=2)

    z_bot = FancyBboxPatch((2.40, 0.25), 9.15, 2.52, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(z_bot)
    ax.text(2.56, 2.58, "Protected 15-State 3D Quaternion ESKF with Three-Layer Mitigation & Re-Acquisition",
            fontsize=8.6, fontweight="bold", color="#166534", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDF4", ec="none", alpha=0.96))

    # --- Left Sensor Column (x = 0.18..1.90) ---
    box(0.18, 4.00, 1.72, 1.15, "GNSS Receiver\n(1 Hz Pos + Vel)\nPotentially Spoofed",
        fc="#FEF2F2", ec="#DC2626", lw=1.5, bold=True, tc="#991B1B")
    box(0.18, 2.35, 1.72, 1.15, "Strapdown IMU\n(100 Hz Accel/Gyro)\n+ Baro & Heading Aid",
        fc="#F1F5F9", ec="#475569", lw=1.35, bold=True)
    box(0.18, 0.65, 1.72, 1.15, "Pitot Airspeed\n(10 Hz True Airspeed)\nSpoof-Immune",
        fc="#ECFDF5", ec="#059669", lw=1.5, bold=True, tc="#065F46")

    # --- Top Shadow Loop Boxes (y = 3.82..5.05) ---
    box(2.60, 3.82, 1.92, 1.22, "Unprotected\nShadow ESKF\n(15-State)\nInnovations $\\nu_p, \\nu_v$",
        fc="#FFFFFF", ec="#2563EB", lw=1.3)
    box(4.85, 3.82, 1.96, 1.22, "Suspicion-Frozen\nWind Estimator\n$\\hat{w}_k$ (Causal)\nFreezes on Drift",
        fc="#FFFFFF", ec="#2563EB", lw=1.3)
    box(7.15, 3.82, 1.95, 1.22, "Coherent Window\nFeatures ($W=20$)\n$\\|\\bar{r}_{\\mathrm{kin}}\\|$, COG,\nAirspeed, $\\nu_v$",
        fc="#FFFFFF", ec="#2563EB", lw=1.3)
    box(9.45, 3.82, 1.90, 1.22, "Random Forest\n+ Causal EMA\nSpoof Prob.\n$p_s(k) \\in [0, 1]$",
        fc="#DBEAFE", ec="#1D4ED8", lw=1.6, bold=True, tc="#1E3A8A")

    # --- Bottom Protected ESKF + 3 Layers (y = 0.48..2.32) ---
    box(2.60, 0.50, 1.90, 1.80, "15-State 3D ESKF\nPropagation (100 Hz)\n$\\delta x=[\\delta p,\\delta v,\\delta\\theta,$\n$\\delta b_a,\\delta b_g]^T$\n+ Baro / Yaw",
        fc="#FFFFFF", ec="#15803D", lw=1.4)
    box(4.85, 1.48, 2.10, 0.84, "Layer 1: Epoch-1\nVelocity Gate ($\\|\\nu_v\\|>\\tau_v$)\nBlocks $v,b_a,\\theta$ Contamination",
        fc="#FEF9C3", ec="#CA8A04", lw=1.4, fs=7.7)
    box(4.85, 0.46, 2.10, 0.84, "Layer 2: Quadratic Soft Gate\n$R_{\\mathrm{eff}}=R_0\\lambda(p_s)$ + 2s Latch\n+ Pitot ADR Coasting",
        fc="#CCFBF1", ec="#0D9488", lw=1.4, fs=7.7)
    box(7.32, 0.82, 2.12, 1.18, "Layer 3: Re-Acquisition\n$p_s < p_{\\mathrm{lo}}$ & Vel Consistent\n& Stationary $\\nu_p$ (std, slope)\n+ Covariance Reset",
        fc="#EDE9FE", ec="#7C3AED", lw=1.4, fs=7.7)
    box(9.78, 0.82, 1.58, 1.18, "Resilient 3D\nNav Output\n$\\hat{p}, \\hat{v}, \\hat{q}$\n(Joseph Update)",
        fc="#DCFCE7", ec="#15803D", lw=1.6, bold=True, tc="#14532D")

    # === Clean Orthogonal Routing Channels ===
    # 1) GNSS (Red) -> Shadow ESKF, Wind Estimator (via top channel y=5.20), and Layer 1/2 (via x=2.12 vertical trunk & y=3.08 corridor!)
    ortho_arrow([(1.90, 4.65), (2.60, 4.65)], color="#DC2626")
    ortho_arrow([(2.15, 4.65), (2.15, 5.18), (5.83, 5.18), (5.83, 5.04)], color="#DC2626", ls="--")
    ortho_arrow([(1.90, 4.30), (2.06, 4.30), (2.06, 3.04), (5.55, 3.04), (5.55, 2.32)],
                color="#DC2626", label="GNSS $z_p, z_v$", lpos=(3.80, 3.04))

    # 2) IMU + Baro/Yaw (Slate) -> Shadow ESKF & Protected ESKF (via x=2.22 vertical trunk)
    ortho_arrow([(1.90, 3.05), (2.22, 3.05), (2.22, 4.22), (2.60, 4.22)], color="#475569")
    ortho_arrow([(1.90, 2.70), (2.22, 2.70), (2.22, 1.40), (2.60, 1.40)], color="#475569")

    # 3) Pitot Airspeed (Emerald) -> Wind Estimator (via x=2.30 & y=3.34 corridor) & Layer 2 ADR (via y=0.35 bottom corridor!)
    ortho_arrow([(1.90, 1.38), (2.31, 1.38), (2.31, 3.34), (5.35, 3.34), (5.35, 3.82)],
                color="#059669", ls="--", label="Airspeed $V_a$", lpos=(3.80, 3.34))
    ortho_arrow([(1.90, 0.90), (2.14, 0.90), (2.14, 0.34), (5.90, 0.34), (5.90, 0.46)],
                color="#059669")

    # 4) Shadow internal chain
    ortho_arrow([(4.52, 4.43), (4.85, 4.43)], color="#2563EB")
    ortho_arrow([(6.81, 4.43), (7.15, 4.43)], color="#2563EB")
    ortho_arrow([(9.10, 4.43), (9.45, 4.43)], color="#2563EB")

    # 5) Wind estimate w_hat downward from Wind Estimator -> Layer 2 ADR (straight down x=6.30? No, through x=4.68 gap between ESKF & Layer 1/2!)
    ortho_arrow([(5.90, 3.82), (5.90, 3.19), (4.68, 3.19), (4.68, 0.72), (4.85, 0.72)],
                color="#059669", ls="--", label="$\\hat{w}_k$", lpos=(5.30, 3.19))

    # 6) Spoof probability p_s(k) downward from RF -> Layer 3 & Layer 2 (via clean y=3.19 corridor & x=7.14 gap!)
    ortho_arrow([(10.40, 3.82), (10.40, 3.19), (8.38, 3.19), (8.38, 2.00)],
                color="#1D4ED8", lw=1.65, label="Spoof Prob. $p_s(k)$", lpos=(9.40, 3.19))
    ortho_arrow([(8.38, 3.19), (7.14, 3.19), (7.14, 0.68), (6.95, 0.68)],
                color="#1D4ED8", lw=1.65)

    # 7) Protected internal forward flow
    ortho_arrow([(4.50, 1.90), (4.85, 1.90)], color="#15803D")
    ortho_arrow([(4.50, 0.96), (4.85, 0.96)], color="#15803D")
    ortho_arrow([(6.95, 1.90), (7.14, 1.90), (7.14, 1.62), (7.32, 1.62)], color="#15803D")
    ortho_arrow([(6.95, 0.96), (7.14, 0.96), (7.14, 1.18), (7.32, 1.18)], color="#15803D")
    ortho_arrow([(9.44, 1.41), (9.78, 1.41)], color="#15803D", lw=1.7)

    save_fig(fig, "fig1_architecture")


# =============================================================================
# Fig. 2: Delay-Window Contamination Mechanism + Pure-INS vs ADR Ablation
# =============================================================================
def make_fig2():
    trc = pd.read_csv(RES / "exp2_trace_pure_ind.csv")
    df2 = pd.read_csv(RES / "exp2_pure_ins_ablation.csv")

    fig = plt.figure(figsize=(11.0, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.58, wspace=0.26)

    plot_methods = ["none", "hard_novg", "hard_vg", "soft_vg_re", "oracle"]
    styles = {
        "none":       dict(color=C["none"], ls="-", lw=1.6),
        "hard_novg":  dict(color=C["hard_novg"], ls="-", lw=2.0),
        "hard_vg":    dict(color=C["hard_vg"], ls="-.", lw=1.8),
        "soft_vg_re": dict(color=C["soft_vg_re"], ls="-", lw=2.0),
        "oracle":     dict(color=C["oracle"], ls="--", lw=1.5),
    }

    panels = [
        (gs[0, 0], "p_err",        "Horizontal Position Error [m]", "(a) Position Error (Industrial MEMS, Pure INS)"),
        (gs[0, 1], "v_err",        "Horizontal Velocity Error [m/s]", "(b) Velocity Error (Delay-Window Injection)"),
        (gs[1, 0], "ba_err",       r"Accel. Bias Error $\|\delta b_a\|$ [m/s$^2$]", "(c) Accelerometer Bias Contamination"),
        (gs[1, 1], "tilt_err_deg", "Attitude Tilt Error [deg]", "(d) Pitch/Roll Tilt Contamination"),
    ]
    for spec, col, ylabel, title in panels:
        ax = fig.add_subplot(spec)
        ax.axvspan(120, 300, color="#FEE2E2", alpha=0.45, zorder=0, label="_nolegend_")
        for m in plot_methods:
            sub = trc[trc.method == m]
            ax.plot(sub["t"], sub[col], label=LABELS[m], **styles[m])
        ax.set_xlim(90, 320)
        ax.set_xlabel("Flight Time [s]")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        if col == "p_err":
            ax.legend(loc="upper left", ncol=2, frameon=True)

    # Bottom wide panel: Pure-INS vs ADR across IMU grades (20 seeds, 95% CI)
    ax_b = fig.add_subplot(gs[2, :])
    combos = [
        ("mems_consumer", False, "Consumer MEMS\n(Pure INS)"),
        ("mems_industrial", False, "Industrial MEMS\n(Pure INS)"),
        ("tactical", False, "Tactical IMU\n(Pure INS)"),
        ("mems_consumer", True, "Consumer MEMS\n(+ Pitot ADR)"),
    ]
    bar_methods = ["none", "hard_novg", "hard_vg", "soft_vg_re", "oracle"]
    x = np.arange(len(combos))
    bw = 0.155
    for idx_m, m in enumerate(bar_methods):
        means, cis = [], []
        for grade, adr, _ in combos:
            vals = df2[(df2.imu_grade == grade) & (df2.use_adr == adr) & (df2.method == m)]["attack_rmse"]
            means.append(vals.mean())
            cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
        off = (idx_m - (len(bar_methods) - 1) / 2) * bw
        bars = ax_b.bar(x + off, means, width=bw * 0.92, yerr=cis, capsize=2.8,
                        color=C[m], edgecolor="#1F2937", linewidth=0.5,
                        label=LABELS[m], error_kw=dict(lw=0.9))
        for b_i, val in enumerate(means):
            ax_b.text(x[b_i] + off, val + cis[b_i] + 4.5, f"{val:.0f}",
                      ha="center", va="bottom", fontsize=7.4, color="#1F2937")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([c[2] for c in combos], fontsize=9.2)
    ax_b.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax_b.set_ylim(0, df2["attack_rmse"].quantile(0.99) * 1.18)
    ax_b.set_title("(e) 20-Seed Attack RMSE Across IMU Grades: Layer-1 Gating, Soft-Gated Framework & ADR ($v_{\\mathrm{pull}}=2.0$ m/s)", loc="left")
    ax_b.legend(loc="upper right", ncol=5, frameon=True, fontsize=7.6)

    save_fig(fig, "fig2_contamination_mechanism")


# =============================================================================
# Fig. 3: Main 30-Seed Monte Carlo Benchmark & Post-Attack Lock-Out Trap
# =============================================================================
def make_fig3():
    df1 = pd.read_csv(RES / "exp1_main_mc.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24})

    # Panel (a): Attack RMSE across 4 step pull rates
    show_m = ["none", "huber", "igg3", "cusum", "hard_vg", "soft_vg_re", "oracle"]
    pulls = [0.2, 0.5, 1.0, 2.0]
    x = np.arange(len(pulls))
    bw = 0.115
    for idx_m, m in enumerate(show_m):
        means, cis = [], []
        for vp in pulls:
            vals = df1[(df1.pull == vp) & (df1.method == m)]["attack_rmse"]
            means.append(vals.mean())
            cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
        off = (idx_m - (len(show_m) - 1) / 2) * bw
        ax1.bar(x + off, means, width=bw * 0.92, yerr=cis, capsize=2.2,
                color=C[m], edgecolor="#1F2937", linewidth=0.45,
                label=LABELS[m], error_kw=dict(lw=0.8))
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{vp:.1f} m/s" for vp in pulls])
    ax1.set_xlabel("Constant Step Pull-Off Rate $v_{\\mathrm{pull}}$")
    ax1.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax1.set_title("(a) 30-Seed Attack RMSE (Consumer MEMS + ADR, 95% CI)", loc="left")
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    # Panel (b): Post-Attack Recovery Stall at t = 360 s (60 s after spoofing stops!)
    df1_s4 = pd.read_csv(RES / "exp1_s4_fp_mckf_eqfpr.csv")
    df1_all = pd.concat([df1[["seed", "pull", "method", "post_err_360"]],
                         df1_s4[df1_s4.method == "fp_mckf_3.0"][["seed", "pull", "method", "post_err_360"]]],
                        ignore_index=True)
    lock_m = ["huber", "igg3", "mcckf", "fp_mckf_3.0", "cusum", "soft_vg", "soft_vg_re", "oracle"]
    pulls_b = [1.0, 2.0]
    xb = np.arange(len(pulls_b))
    bw2 = 0.098
    for idx_m, m in enumerate(lock_m):
        means, cis = [], []
        for vp in pulls_b:
            vals = df1_all[(df1_all.pull == vp) & (df1_all.method == m)]["post_err_360"]
            means.append(vals.mean())
            cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
        off = (idx_m - (len(lock_m) - 1) / 2) * bw2
        ax2.bar(xb + off, means, width=bw2 * 0.90, yerr=cis, capsize=1.8,
                color=C[m], edgecolor="#1F2937", linewidth=0.45,
                label=LABELS[m], error_kw=dict(lw=0.75))
        for j, val in enumerate(means):
            ax2.text(xb[j] + off, val + cis[j] + 8.0, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"$v_{{\\mathrm{{pull}}}} = {vp:.1f}$ m/s" for vp in pulls_b])
    ax2.set_ylabel("Post-Attack Residual Error at $t=360$ s [m]")
    ax2.set_ylim(0, 680)
    ax2.set_title("(b) Post-Attack Recovery Stall (60 s After Attack Ends)", loc="left")
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.9)

    save_fig(fig, "fig3_main_mc_and_lockout")


# =============================================================================
# Fig. 4: Delay-Error Phase Boundary & Zero-Shot Smooth-Ramp Pull-Off
# =============================================================================
def make_fig4():
    df1 = pd.read_csv(RES / "exp1_main_mc.csv")
    df3 = pd.read_csv(RES / "exp3_ramp_pulloff.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"wspace": 0.28})

    # Panel (a): Delay-error operating regime curve
    pulls = [0.2, 0.5, 1.0, 2.0]
    for m, mk, ls in [
        ("none", "o", "-"), ("igg3", "s", "-."), ("hard_vg", "^", ":"),
        ("soft_vg_re", "D", "-"), ("oracle", "x", "--"),
    ]:
        g = df1[df1.method == m].groupby("pull")["attack_rmse"]
        mu = [g.mean()[p] for p in pulls]
        ci = [1.96 * g.std()[p] / np.sqrt(g.count()[p]) for p in pulls]
        ax1.errorbar(pulls, mu, yerr=ci, marker=mk, linestyle=ls, color=C[m],
                     capsize=3, label=LABELS[m])
    ax1.axvspan(0.12, 0.36, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.text(0.24, 108, "Sub-noise\nbreak-even\nregime", ha="center", va="center",
             fontsize=7.8, color="#92400E", fontweight="bold")
    ax1.set_xlim(0.12, 2.12)
    ax1.set_ylim(10, 225)
    ax1.set_xlabel("Step Pull-Off Rate $v_{\\mathrm{pull}}$ [m/s]")
    ax1.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax1.set_title("(a) Delay–Error Boundary (30 Seeds, 95% CI)", loc="left")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.14, 0.99), frameon=True, fontsize=8.0)

    # Panel (b): Zero-shot smooth-ramp pull-off (a_pull = 0.02, 0.05, 0.10 m/s^2)
    ramps = [0.02, 0.05, 0.10]
    show_m = ["none", "huber", "igg3", "cusum", "hard_vg", "soft_vg_re", "oracle"]
    x = np.arange(len(ramps))
    bw = 0.115
    for idx_m, m in enumerate(show_m):
        means, cis = [], []
        for ap in ramps:
            vals = df3[(df3.a_pull == ap) & (df3.method == m)]["attack_rmse"]
            means.append(vals.mean())
            cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
        off = (idx_m - (len(show_m) - 1) / 2) * bw
        ax2.bar(x + off, means, width=bw * 0.90, yerr=cis, capsize=2.2,
                color=C[m], edgecolor="#1F2937", linewidth=0.45,
                label=LABELS[m], error_kw=dict(lw=0.8))
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{ap:.2f} m/s$^2$" for ap in ramps])
    ax2.set_ylim(0, 265)
    ax2.set_xlabel("Smooth-Ramp Acceleration $a_{\\mathrm{pull}}$ ($v_{\\mathrm{cap}}=2.0$ m/s)")
    ax2.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax2.set_title("(b) Zero-Shot Smooth-Ramp Pull-Off (20 Seeds)", loc="left")
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)

    save_fig(fig, "fig4_delay_error_and_ramp")


# =============================================================================
# Fig. 5: Directional Complementarity & Wind Disturbance Stress Test
# =============================================================================
def make_fig5():
    df4 = pd.read_csv(RES / "exp4_angle_ablation.csv")
    df5 = pd.read_csv(RES / "exp5_wind_stress.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.1), gridspec_kw={"wspace": 0.34})

    # Panel (a): Pull-angle complementarity
    angles = [0, 45, 90, 135, 180]
    f_styles = [
        ("innov_only",    "Innovations Only",            "#6B7280", "o", ":"),
        ("cog_only",      "Innov. + COG–Heading",        "#EA580C", "s", "--"),
        ("airspeed_only", "Innov. + Airspeed Mag.",      "#0D9488", "^", "-."),
        ("full_windcomp", "Proposed Wind-Comp. 2D Vec.", "#1D4ED8", "D", "-"),
    ]
    for fm, lab, col, mk, ls in f_styles:
        g = df4[df4.feature_mode == fm].groupby("angle_deg")["attack_tpr"]
        mu = [g.mean()[a] * 100 for a in angles]
        ci = [1.96 * g.std()[a] / np.sqrt(g.count()[a]) * 100 for a in angles]
        ax1.errorbar(angles, mu, yerr=ci, marker=mk, linestyle=ls, color=col, capsize=3, label=lab)
    ax1.set_xticks(angles)
    ax1.set_xticklabels([f"{a}°" for a in angles])
    ax1.set_ylim(5, 108)
    ax1.set_xlabel("Relative Pull-Off Angle $\\Delta\\theta$ (Transit Leg)")
    ax1.set_ylabel("Sustained Attack TPR [%]")
    ax1.set_title("(a) Angle Complementarity ($1.0$ m/s)", loc="left")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panel (b) & (c): Wind stress (0-6 m/s) — Attack RMSE & Recall
    winds = [0.0, 2.0, 4.0, 6.0]
    w_styles = [
        ("uncomp_legacy", "Uncompensated Legacy RF", "#DC2626", "s", "--"),
        ("full_windcomp", "Proposed Wind-Comp. RF",  "#1D4ED8", "D", "-"),
    ]
    for fm, lab, col, mk, ls in w_styles:
        g = df5[df5.feature_mode == fm].groupby("wind_speed")["attack_rmse"]
        mu = [g.mean()[w] for w in winds]
        ci = [1.96 * g.std()[w] / np.sqrt(g.count()[w]) for w in winds]
        ax2.errorbar(winds, mu, yerr=ci, marker=mk, linestyle=ls, color=col, capsize=3, label=lab)
    ax2.set_xticks(winds)
    ax2.set_ylim(15, 118)
    ax2.set_xlabel("Ambient Wind Speed [m/s]")
    ax2.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax2.set_title("(b) Attack RMSE vs. Ambient Wind", loc="left")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    for fm, lab, col, mk, ls in w_styles:
        g = df5[df5.feature_mode == fm].groupby("wind_speed")["attack_tpr"]
        mu = [g.mean()[w] * 100 for w in winds]
        ci = [1.96 * g.std()[w] / np.sqrt(g.count()[w]) * 100 for w in winds]
        ax3.errorbar(winds, mu, yerr=ci, marker=mk, linestyle=ls, color=col, capsize=3, label=lab)
    ax3.set_xticks(winds)
    ax3.set_ylim(0, 100)
    ax3.set_xlabel("Ambient Wind Speed [m/s]")
    ax3.set_ylabel("Sustained Attack TPR [%]")
    ax3.set_title("(c) Detection Recall vs. Ambient Wind", loc="left")
    ax3.legend(loc="upper left", frameon=True, fontsize=7.8)

    save_fig(fig, "fig5_angle_and_wind")


# =============================================================================
# Fig. 6: Gate Smoothness, Post-Attack Recovery Trace & Sensitivity Sweeps
# =============================================================================
def make_fig6():
    trc = pd.read_csv(RES / "exp2_trace_adr_mems.csv")
    df6 = pd.read_csv(RES / "exp6_sensitivity.csv")

    fig = plt.figure(figsize=(12.8, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.40, 1.0, 1.0], wspace=0.46)

    # Panel (a): Recovery trace vs IGG-III & MCCKF lockout
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(120, 300, color="#FEE2E2", alpha=0.45, zorder=0)
    for m, ls in [("mcckf", "-."), ("igg3", "--"), ("soft_vg", (0, (3, 1.5))), ("soft_vg_re", "-"), ("oracle", ":")]:
        sub = trc[trc.method == m]
        if len(sub) > 0:
            ax1.plot(sub["t"], sub["p_err"], color=C[m], ls=ls, label=LABELS[m])
    sub_re = trc[trc.method == "soft_vg_re"]
    re_pts = sub_re[sub_re["reacq_event"] == True]
    if len(re_pts) > 0:
        t_re = float(re_pts["t"].iloc[0])
        ax1.axvline(t_re, color="#7C3AED", ls="--", lw=1.2)
        ax1.annotate(f"Re-acq.\n($t={t_re:.0f}$ s)", xy=(t_re, 15), xytext=(t_re - 52, 115),
                     fontsize=7.8, color="#5B21B6", fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.0))
    ax1.set_xlim(100, 360)
    ax1.set_xlabel("Flight Time [s]")
    ax1.set_ylabel("Horizontal Position Error [m]")
    ax1.set_title("(a) Recovery vs. Robust-KF Stall ($2.0$ m/s)", loc="left")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.3)

    # Panel (b): Velocity gate multiplier k_v sensitivity
    ax2 = fig.add_subplot(gs[0, 1])
    sub_vg = df6[df6.sweep == "vel_gate_k"].copy()
    sub_vg["k_num"] = sub_vg["param"].str.replace("k=", "", regex=False).astype(float)
    g_atk = sub_vg.groupby("k_num")["attack_rmse"]
    g_ben = sub_vg.groupby("k_num")["benign_rmse"]
    ks = sorted(sub_vg["k_num"].unique())
    l1 = ax2.errorbar(ks, [g_atk.mean()[k] for k in ks],
                      yerr=[1.96 * g_atk.std()[k] / np.sqrt(g_atk.count()[k]) for k in ks],
                      marker="o", color=C["soft_vg_re"], capsize=3, label="Attack RMSE")
    ax2.set_xlabel("Velocity-Gate Multiplier $k_v$")
    ax2.set_ylabel("Attack RMSE [m]", color=C["soft_vg_re"])
    ax2.tick_params(axis="y", labelcolor=C["soft_vg_re"])
    ax2.set_ylim(0, max(g_atk.mean()) * 1.65)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.errorbar(ks, [g_ben.mean()[k] for k in ks],
                        yerr=[1.96 * g_ben.std()[k] / np.sqrt(g_ben.count()[k]) for k in ks],
                        marker="s", ls="--", color=C["huber"], capsize=3, label="Benign RMSE")
    ax2_r.set_ylabel("Benign RMSE [m]", color=C["huber"])
    ax2_r.tick_params(axis="y", labelcolor=C["huber"])
    ax2_r.set_ylim(0, max(g_ben.mean()) * 2.5)
    ax2.legend([l1, l2], ["Attack RMSE (left)", "Benign RMSE (right)"],
               loc="upper right", frameon=True, fontsize=7.4)
    ax2.set_title("(b) Velocity-Gate Stability Plateau", loc="left")

    # Panel (c): Deadband sensitivity
    ax3 = fig.add_subplot(gs[0, 2])
    sub_db = df6[df6.sweep == "deadband"].copy()
    db_order = ["[0.2,0.80]", "[0.3,0.90]", "[0.4,0.95]"]
    xb = np.arange(len(db_order))
    atk_m = [sub_db[sub_db.param == p]["attack_rmse"].mean() for p in db_order]
    ben_m = [sub_db[sub_db.param == p]["benign_rmse"].mean() for p in db_order]
    ax3.bar(xb - 0.18, atk_m, width=0.34, color=C["soft_vg_re"], edgecolor="#1F2937", lw=0.5, label="Attack RMSE [m]")
    ax3.bar(xb + 0.18, ben_m, width=0.34, color=C["huber"], edgecolor="#1F2937", lw=0.5, label="Benign RMSE [m]")
    for i in range(len(db_order)):
        ax3.text(xb[i] - 0.18, atk_m[i] + 1.5, f"{atk_m[i]:.1f}", ha="center", fontsize=7.6)
        ax3.text(xb[i] + 0.18, ben_m[i] + 1.5, f"{ben_m[i]:.1f}", ha="center", fontsize=7.6)
    ax3.set_xticks(xb)
    ax3.set_xticklabels(["[0.20,0.80]", "[0.30,0.90]\n(Default)", "[0.40,0.95]"], fontsize=8.0)
    ax3.set_ylabel("Horizontal RMSE [m]")
    ax3.set_ylim(0, max(atk_m) * 1.36)
    ax3.set_title("(c) Deadband $[p_{\\mathrm{lo}}, p_{\\mathrm{hi}}]$ Trade-off", loc="left")
    ax3.legend(loc="upper left", frameon=True, fontsize=7.6)

    save_fig(fig, "fig6_gate_reacq_sensitivity")


# =============================================================================
# Fig. 7: Real Outdoor Pixhawk 6X Fixed-Wing Validation (IDF_DS)
# =============================================================================
def make_fig7():
    show = pd.read_csv(RES / "exp7_real_showcase_lap080.csv")
    df7 = pd.read_csv(RES / "exp7_real_pixhawk.csv")

    fig = plt.figure(figsize=(11.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    # Panel (a): 2D NED flight path on unseen lap_080
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(show["true_E"], show["true_N"], color="#111827", lw=2.2, label="PX4 EKF2 Reference")
    ax1.plot(show["spoof_E"], show["spoof_N"], color="#DC2626", ls=":", lw=1.4, alpha=0.85, label="Spoofed GPS ($2.0$ m/s)")
    ax1.plot(show["igg3_E"], show["igg3_N"], color=C["igg3"], ls="-.", lw=1.6, label="IGG-III RKF")
    ax1.plot(show["soft_vg_re_E"], show["soft_vg_re_N"], color=C["soft_vg_re"], lw=2.0, label="Proposed (Soft+VG+Re)")
    ax1.plot(show["oracle_E"], show["oracle_N"], color="#059669", ls="--", lw=1.4, label="Known-Mask ADR Ref.")
    ax1.set_xlabel("East Position [m]")
    ax1.set_ylabel("North Position [m]")
    ax1.set_title("(a) Unseen Pixhawk 6X Circuit (lap_080, 3.98 km)", loc="left")
    ax1.axis("equal")
    ax1.legend(loc="best", frameon=True, fontsize=7.4)

    # Panel (b): Time-series error on unseen lap_080
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(75, 195, color="#FEE2E2", alpha=0.45, zorder=0)
    for m, ls in [("none", "-"), ("igg3", "-."), ("mcckf", (0, (4, 1.5))), ("soft_vg", "--"), ("soft_vg_re", "-"), ("oracle", ":")]:
        if f"{m}_err" in show.columns:
            ax2.plot(show["t"], show[f"{m}_err"], color=C[m], ls=ls, label=LABELS[m])
    ax2.set_xlim(40, show["t"].max())
    ax2.set_xlabel("Flight Time [s]")
    ax2.set_ylabel("Horizontal Position Error [m]")
    ax2.set_title("(b) Error & Recovery Trace (lap_080, $v_{\\mathrm{pull}}=2.0$ m/s)", loc="left")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.2, ncol=2)

    # Panel (c): Flight-level (N=8 unseen laps, 3 pull dirs/lap averaged per lap; df=7 95% t-CI)
    ax3 = fig.add_subplot(gs[1, :])
    conds = ["step_0.5", "step_1.0", "step_2.0", "step_3.0", "ramp_0.05"]
    cond_labels = ["Step 0.5 m/s\n(Sub-Gust Floor)", "Step 1.0 m/s\n(Transition)",
                   "Step 2.0 m/s", "Step 3.0 m/s", "Zero-Shot Ramp\n0.05 m/s$^2$"]
    show_m = ["none", "huber", "igg3", "mcckf", "cusum", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]
    x = np.arange(len(conds))
    bw = 0.092
    for idx_m, m in enumerate(show_m):
        means, cis = [], []
        for cd in conds:
            lap_means = df7[(df7.condition == cd) & (df7.method == m)].groupby("lap")["attack_rmse"].mean()
            means.append(lap_means.mean())
            t_crit = float(stats.t.ppf(0.975, len(lap_means) - 1))
            cis.append(t_crit * lap_means.std(ddof=1) / np.sqrt(len(lap_means)))
        off = (idx_m - (len(show_m) - 1) / 2) * bw
        ax3.bar(x + off, means, width=bw * 0.90, yerr=cis, capsize=1.8,
                color=C[m], edgecolor="#1F2937", linewidth=0.45,
                label=LABELS[m], error_kw=dict(lw=0.72))
    ax3.set_xticks(x)
    ax3.set_xticklabels(cond_labels, fontsize=8.8)
    ax3.set_ylim(0, 405)
    ax3.set_ylabel("Attack-Window Horizontal RMSE [m]")
    ax3.set_title("(c) Unseen Pixhawk 6X Offline Replay (8 Unseen Laps, 3 Dirs/Lap; Flight-Level 95% CI, df = 7)", loc="left")
    ax3.legend(loc="upper left", ncol=5, frameon=True, fontsize=7.2)

    save_fig(fig, "fig7_real_pixhawk6x")


# =============================================================================
# Fig. 8: Classifier Backbones, Benign Wind-Shear Boundary & Post-Attack Median
# =============================================================================
def make_fig8():
    df9a = pd.read_csv(RES / "exp9a_classifiers.csv")
    df9b = pd.read_csv(RES / "exp9b_wind_shear.csv")
    df1 = pd.read_csv(RES / "exp1_main_mc.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3), gridspec_kw={"wspace": 0.48})

    # Panel (a): Classifier Backbone Generalization on Real Pixhawk 6X (AUC vs Benign FPR, 24 trials)
    sub_r = df9a[df9a.domain == "real_pixhawk"].copy()
    order = ["LogReg", "RF_50_d8", "RF_300_d12", "HistGB", "MLP_64_32"]
    sub_r = sub_r.set_index("model").loc[order]
    short_names = {"LogReg": "LogReg", "RF_50_d8": "RF-50", "RF_300_d12": "RF-300",
                   "HistGB": "HistGB", "MLP_64_32": "MLP"}
    pretty = [f"{short_names[m]}\n({sub_r.loc[m, 'infer_ms']:.2f}ms)" for m in order]
    x = np.arange(len(order))
    b1 = ax1.bar(x - 0.19, sub_r["roc_auc"] * 100.0, width=0.36, color="#1D4ED8",
                 edgecolor="#1F2937", lw=0.5, label="ROC-AUC [%]")
    b2 = ax1.bar(x + 0.19, sub_r["benign_fpr_pct"], width=0.36, color="#DC2626",
                 edgecolor="#1F2937", lw=0.5, label="Benign FPR [%]")
    for i, (auc_v, fpr_v) in enumerate(zip(sub_r["roc_auc"] * 100.0, sub_r["benign_fpr_pct"])):
        ax1.text(x[i] - 0.19, auc_v + 1.8, f"{auc_v:.1f}", ha="center", fontsize=7.1, color="#1E3A8A", fontweight="bold")
        ax1.text(x[i] + 0.19, fpr_v + 1.8, f"{fpr_v:.1f}", ha="center", fontsize=7.1, color="#991B1B", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pretty, fontsize=7.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Score / False-Alarm Rate [%]")
    ax1.set_title("(a) Real Pixhawk 6X Classifier Ablation", loc="left")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel (b): Exp 9B Benign Physical Wind-Shear Stress Test (0-3 m/s)
    g9b = df9b.groupby("shear_ms")
    dws = sorted(df9b["shear_ms"].unique())
    fpr_m = [g9b["post_shear_fpr"].mean()[d] * 100.0 for d in dws]
    fpr_ci = [1.96 * g9b["post_shear_fpr"].std()[d] / np.sqrt(g9b["post_shear_fpr"].count()[d]) * 100.0 for d in dws]
    rmse_m = [g9b["rmse_soft_vg_re"].mean()[d] for d in dws]
    rmse_ci = [1.96 * g9b["rmse_soft_vg_re"].std()[d] / np.sqrt(g9b["rmse_soft_vg_re"].count()[d]) for d in dws]
    l1 = ax2.errorbar(dws, fpr_m, yerr=fpr_ci, marker="o", color="#DC2626", capsize=3, label="Post-Shear FPR [%]")
    ax2.axvspan(-0.1, 0.65, color="#DCFCE7", alpha=0.55, zorder=0)
    ax2.set_xlim(-0.1, 3.15)
    ax2.set_ylim(-3, 118)
    ax2.set_xlabel("Benign Wind-Shear Step $\\Delta w$ [m/s] (15 s Ramp)")
    ax2.set_ylabel("Post-Shear Benign FPR [%]", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.errorbar(dws, rmse_m, yerr=rmse_ci, marker="s", ls="--", color="#1D4ED8", capsize=3, label="Soft+VG+Re RMSE [m]")
    ax2_r.set_ylabel("Post-Shear Tracking RMSE [m]", color="#1D4ED8")
    ax2_r.tick_params(axis="y", labelcolor="#1D4ED8")
    ax2_r.set_ylim(-5, 290)
    ax2.legend([l1, l2], ["Post-Shear FPR (left)", "Tracking RMSE (right)"],
               loc="upper left", frameon=True, fontsize=7.4)
    ax2.set_title("(b) Benign Physical Wind-Shear Boundary", loc="left")

    # Panel (c): Mean vs. Median Post-Attack Residual at t=360 s (Exp 1, 2.0 m/s)
    m_list = ["huber", "igg3", "mcckf", "cusum", "soft_vg", "soft_vg_re", "oracle"]
    m_short = ["Huber", "IGG-III", "CW-ESKF", "CUSUM", "Soft+VG", "Proposed", "KM-Ref"]
    sub2 = df1[df1.pull == 2.0]
    means = [sub2[sub2.method == m]["post_err_360"].mean() for m in m_list]
    meds = [sub2[sub2.method == m]["post_err_360"].median() for m in m_list]
    xc = np.arange(len(m_list))
    ax3.bar(xc - 0.19, means, width=0.36, color="#64748B", edgecolor="#1F2937", lw=0.5, label="Mean Post@360 [m]")
    ax3.bar(xc + 0.19, meds, width=0.36, color="#0D9488", edgecolor="#1F2937", lw=0.5, label="Median Post@360 [m]")
    for i, (mn, md) in enumerate(zip(means, meds)):
        ax3.text(xc[i] - 0.19, mn + 8, f"{mn:.0f}" if mn >= 20 else f"{mn:.1f}", ha="center", fontsize=6.8, rotation=90)
        ax3.text(xc[i] + 0.19, md + 8, f"{md:.0f}" if md >= 20 else f"{md:.2f}", ha="center", fontsize=6.8, rotation=90, color="#0F766E", fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(m_short, fontsize=7.6, rotation=22, ha="right")
    ax3.set_ylim(0, 485)
    ax3.set_ylabel("Post-Attack Error at $t=360$ s [m]")
    ax3.set_title("(c) Mean vs. Median Recovery ($2.0$ m/s)", loc="left")
    ax3.legend(loc="upper right", frameon=True, fontsize=7.5)

    save_fig(fig, "fig8_classifiers_and_windshear")


if __name__ == "__main__":
    print("Generating all 8 publication figures...", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("ALL 8 FIGURES GENERATED SUCCESSFULLY!", flush=True)
