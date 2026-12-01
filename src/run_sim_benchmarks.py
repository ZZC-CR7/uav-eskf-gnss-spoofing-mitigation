# -*- coding: utf-8 -*-
"""Full SCI-grade 3D Strapdown INS/GNSS Simulation Benchmark Suite for C3.

Generates verified CSVs under ../results/:
  - exp1_main_mc.csv         : 30 seeds x 4 step pull rates x 10 methods
  - exp1_benign_only.csv     : 30 seeds benign-only FPR & accuracy
  - exp1_stats.csv           : Paired t-test, Wilcoxon p-value, 95% CI
  - exp2_pure_ins_ablation.csv : 20 seeds x 3 IMU grades x Pure-INS vs ADR
  - exp2_trace_pure_ind.csv  : Epoch-by-epoch trace (Industrial MEMS, Pure INS)
  - exp2_trace_adr_mems.csv  : Epoch-by-epoch trace (Consumer MEMS, ADR-aided)
  - exp3_ramp_pulloff.csv    : 20 seeds x 3 smooth-ramp accel rates x 10 methods (zero-shot detector)
  - exp4_angle_ablation.csv  : 20 seeds x 5 pull angles x 4 feature sets
  - exp5_wind_stress.csv     : 20 seeds x 4 wind speeds x (uncomp_legacy vs full_windcomp)
  - exp6_sensitivity.csv     : 15 seeds velocity-gate k, deadband, lambda_v sweeps
  - exp8_runtime.csv         : Per-epoch timing benchmarks
"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

from trajectory3d import Trajectory3D
from sensors3d import Sensors3D
from eskf3d import ESKF3D, run_eskf_strategy, soft_weight
from detector3d import extract_features_3d, train_rf_detector, predict_probs_3d

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)

DT = 0.01
T_TOTAL = 360.0
T_ATTACK = 120.0
T_END = 300.0
PULLS = [0.2, 0.5, 1.0, 2.0]
METHODS = ["none", "nis", "huber", "igg3", "mcckf", "cusum",
           "hard_novg", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]
N_JOBS = 20


# =============================================================================
# Detector Training Helper (strictly separated seeds 100..119)
# =============================================================================
def _gen_train_seed(seed, feature_mode="full_windcomp", wind_list=(0.0, 2.0, 4.0, 6.0)):
    out = []
    # Benign-only runs across wind speeds (anchors ultra-low benign FPR)
    for j, ws in enumerate(wind_list):
        gust = 0.25 + 0.05 * ws
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed * 20 + j,
                          wind_speed=ws, wind_gust_std=gust)
        sb = Sensors3D(tr, seed=seed * 20 + j)
        out.append((extract_features_3d(sb, feature_mode=feature_mode),
                    sb.attack_mask_gnss.astype(int)))
    # Step pull-off runs across random winds in [0, 6] m/s for physically detectable pull rates
    # (0.2 m/s is deliberately held out as a sub-noise boundary test in Exp 1!)
    rng = np.random.default_rng(seed + 12345)
    for vp in [0.5, 1.0, 2.0]:
        ws = float(rng.uniform(0.0, 6.0))
        gust = 0.25 + 0.05 * ws
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed,
                          wind_speed=ws, wind_gust_std=gust)
        s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
        out.append((extract_features_3d(s, feature_mode=feature_mode),
                    s.attack_mask_gnss.astype(int)))
    return out


def build_detector(feature_mode="full_windcomp", n_train_seeds=20):
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_gen_train_seed)(seed, feature_mode=feature_mode)
        for seed in range(100, 100 + n_train_seeds)
    )
    tr_data = [x for sub in nested for x in sub]
    clf = train_rf_detector(tr_data, warmup_drop=45, class_weight=None)
    print(f"  [Detector {feature_mode}] trained on {n_train_seeds} seeds "
          f"({len(tr_data)} flights) in {time.time()-t0:.1f}s", flush=True)
    return clf


# =============================================================================
# Experiment 1: Main 30-seed Monte Carlo + Benign-only + Paired Statistics
# =============================================================================
def _eval_exp1_pair(seed, vp, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)

    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    fa_05 = int(np.sum(ps[45:g_a] >= 0.5))
    fa_03 = int(np.sum(ps[45:g_a] >= 0.3))
    atk_ps = ps[g_a:g_e]
    det_delay = float(np.argmax(atk_ps >= 0.5)) if np.any(atk_ps >= 0.5) else np.nan
    atk_tpr = float(np.mean(atk_ps >= 0.5))

    rows = []
    for m in METHODS:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.0, record_trace=True
        )
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        post = err[i_e:]
        rec_s = float(np.argmax(post < 5.0) * DT) if np.any(post < 5.0) else np.nan
        # Smoothness: max single-epoch change in effective gate weight w_eff
        max_dw = float(np.max(np.abs(np.diff(trc["w_eff"]))))
        premature_reacq = bool(np.any(trc["reacq_event"][g_a:g_e]))
        post_reacq = bool(np.any(trc["reacq_event"][g_e:]))
        rows.append(dict(
            seed=seed, pull=vp, method=m,
            benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            attack_max=float(np.max(err[i_a:i_e])),
            end_err_300=float(err[i_e - 1]),
            post_err_360=float(err[-1]),
            recovery_s=rec_s,
            det_delay_s=det_delay,
            attack_tpr=atk_tpr,
            fa_05_s=fa_05,
            fa_03_s=fa_03,
            max_ba_err=float(trc["ba_err"][g_a:g_e].max()),
            max_tilt_deg=float(trc["tilt_err_deg"][g_a:g_e].max()),
            max_dw=max_dw,
            premature_reacq=premature_reacq,
            post_reacq=post_reacq,
        ))
    return rows


def _eval_benign_only(seed, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed + 500, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed + 500)
    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    n_eval = len(ps) - 45
    fa_05 = int(np.sum(ps[45:] >= 0.5))
    fa_03 = int(np.sum(ps[45:] >= 0.3))
    out = dict(seed=seed, n_eval=n_eval, fa_05=fa_05, fa_03=fa_03,
               fpr_05=fa_05 / n_eval, fpr_03=fa_03 / n_eval)
    for m in ["none", "soft_vg_re"]:
        p_h, _, _ = run_eskf_strategy(s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
                                      use_airdata_coasting=True, sigma_adr=1.0)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        out[f"rmse_{m}"] = float(np.sqrt(np.mean(err[6000:] ** 2)))
    return out


def run_exp1(clf):
    print("\n=== Running Exp 1: Main 30-seed Monte Carlo & Benign-Only ===", flush=True)
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_exp1_pair)(seed, vp, clf)
        for seed in range(30) for vp in PULLS
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp1_main_mc.csv", index=False)

    # Benign-only flights
    ben_rows = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_benign_only)(seed, clf) for seed in range(30)
    )
    df_ben = pd.DataFrame(ben_rows)
    df_ben.to_csv(OUT / "exp1_benign_only.csv", index=False)

    # Paired statistical tests (soft_vg_re vs none, igg3, hard_vg)
    stat_rows = []
    for vp in PULLS:
        sub = df[df.pull == vp]
        piv = sub.pivot(index="seed", columns="method", values="attack_rmse")
        for ref_m in ["none", "igg3", "hard_vg", "hard_novg", "oracle"]:
            for tgt_m in ["soft_vg", "soft_vg_re"]:
                diff = piv[tgt_m] - piv[ref_m]
                t_stat, p_t = stats.ttest_rel(piv[tgt_m], piv[ref_m])
                try:
                    w_stat, p_w = stats.wilcoxon(diff)
                except Exception:
                    w_stat, p_w = np.nan, np.nan
                ci95 = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
                stat_rows.append(dict(
                    pull=vp, target=tgt_m, baseline=ref_m,
                    mean_diff=float(diff.mean()), std_diff=float(diff.std(ddof=1)),
                    ci95_lo=float(ci95[0]), ci95_hi=float(ci95[1]),
                    t_stat=float(t_stat), p_ttest=float(p_t), p_wilcoxon=float(p_w),
                ))
    pd.DataFrame(stat_rows).to_csv(OUT / "exp1_stats.csv", index=False)

    print(f"Exp 1 finished in {time.time()-t0:.1f}s")
    print(f"Benign-only (30 flights x 315s): mean FPR>=0.5 = {df_ben.fpr_05.mean()*100:.3f}%, "
          f"FA-free flights = {(df_ben.fa_05==0).sum()}/30, "
          f"RMSE none={df_ben.rmse_none.mean():.2f}m vs soft_vg_re={df_ben.rmse_soft_vg_re.mean():.2f}m")
    print(df.groupby(["pull", "method"])[["attack_rmse", "end_err_300", "post_err_360", "recovery_s"]]
            .mean().round(2).to_string(), flush=True)


# =============================================================================
# Experiment 2: Pure-INS vs ADR Delay-Window Contamination Ablation + Traces
# =============================================================================
def _eval_exp2_run(seed, grade, use_adr, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed, imu_grade=grade).inject_step_pulloff(T_ATTACK, T_END, 2.0)
    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    rows = []
    for m in ["none", "hard_novg", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=use_adr, sigma_adr=1.0, record_trace=True
        )
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, imu_grade=grade, use_adr=use_adr, method=m,
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            end_err_300=float(err[i_e - 1]),
            max_v_err=float(trc["v_err"][g_a:g_e].max()),
            max_ba_err=float(trc["ba_err"][g_a:g_e].max()),
            max_tilt_deg=float(trc["tilt_err_deg"][g_a:g_e].max()),
        ))
    return rows


def run_exp2(clf):
    print("\n=== Running Exp 2: Delay-Window Contamination & Pure-INS vs ADR ===", flush=True)
    t0 = time.time()
    combos = [
        ("mems_consumer", False),
        ("mems_industrial", False),
        ("tactical", False),
        ("mems_consumer", True),
    ]
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_exp2_run)(seed, grade, adr, clf)
        for grade, adr in combos for seed in range(20)
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp2_pure_ins_ablation.csv", index=False)

    # Save rich epoch-by-epoch traces for seed=0 (for Fig. 2 and Fig. 6!)
    for tag, grade, adr in [
        ("exp2_trace_pure_ind.csv", "mems_industrial", False),
        ("exp2_trace_adr_mems.csv", "mems_consumer", True),
    ]:
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=0, wind_speed=2.0, wind_gust_std=0.35)
        s = Sensors3D(tr, seed=0, imu_grade=grade).inject_step_pulloff(T_ATTACK, T_END, 2.0)
        F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
        ps = predict_probs_3d(clf, F, warmup_zero=45)
        t_rows = []
        for m in ["none", "nis", "huber", "igg3", "hard_novg", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]:
            _, _, trc = run_eskf_strategy(
                s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
                use_airdata_coasting=adr, sigma_adr=1.0, record_trace=True
            )
            df_t = pd.DataFrame(trc)
            df_t["method"] = m
            t_rows.append(df_t)
        pd.concat(t_rows, ignore_index=True).to_csv(OUT / tag, index=False)

    print(f"Exp 2 finished in {time.time()-t0:.1f}s")
    print(df.groupby(["imu_grade", "use_adr", "method"])[["attack_rmse", "end_err_300", "max_ba_err", "max_tilt_deg"]]
            .mean().round(3).to_string(), flush=True)


# =============================================================================
# Experiment 3: Smooth-Ramp Pull-Off Adversarial Stress Test (Zero-Shot Detector)
# =============================================================================
def _eval_exp3_pair(seed, a_pull, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_ramp_pulloff(T_ATTACK, T_END, a_pull=a_pull, v_cap=2.0)
    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    atk_ps = ps[g_a:g_e]
    det_delay = float(np.argmax(atk_ps >= 0.5)) if np.any(atk_ps >= 0.5) else np.nan
    rows = []
    for m in METHODS:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.0, record_trace=True
        )
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, a_pull=a_pull, method=m,
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            end_err_300=float(err[i_e - 1]),
            post_err_360=float(err[-1]),
            det_delay_s=det_delay,
            vg_triggers_atk=int(np.sum(trc["vel_gated"][g_a:g_e])),
        ))
    return rows


def run_exp3(clf):
    print("\n=== Running Exp 3: Smooth-Ramp Pull-Off Stress Test (20 seeds) ===", flush=True)
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_exp3_pair)(seed, ap, clf)
        for seed in range(20) for ap in [0.02, 0.05, 0.10]
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp3_ramp_pulloff.csv", index=False)
    print(f"Exp 3 finished in {time.time()-t0:.1f}s")
    print(df.groupby(["a_pull", "method"])[["attack_rmse", "end_err_300", "post_err_360", "det_delay_s"]]
            .mean().round(2).to_string(), flush=True)


# =============================================================================
# Experiment 4: Pull-Angle Directional Complementarity & Feature Ablation
# =============================================================================
def _eval_exp4_pair(seed, ang_deg, fmode, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35,
                      straight_cruise=True)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(
        T_ATTACK, T_END, v_pull=1.0, direction_deg=ang_deg, relative_to_heading=True
    )
    F, wh = extract_features_3d(s, feature_mode=fmode, return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    atk_ps = ps[g_a:g_e]
    det_delay = float(np.argmax(atk_ps >= 0.5)) if np.any(atk_ps >= 0.5) else np.nan
    atk_tpr = float(np.mean(atk_ps >= 0.5))
    ben_fpr = float(np.mean(ps[45:g_a] >= 0.5))
    p_h, _, _ = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                  use_airdata_coasting=True, sigma_adr=1.0)
    err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
    return dict(
        seed=seed, angle_deg=ang_deg, feature_mode=fmode,
        det_delay_s=det_delay, attack_tpr=atk_tpr, benign_fpr=ben_fpr,
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
    )


def run_exp4(clf_full):
    print("\n=== Running Exp 4: Pull-Angle Complementarity & Feature Ablation ===", flush=True)
    t0 = time.time()
    clfs = {
        "full_windcomp": clf_full,
        "cog_only": build_detector("cog_only", n_train_seeds=16),
        "airspeed_only": build_detector("airspeed_only", n_train_seeds=16),
        "innov_only": build_detector("innov_only", n_train_seeds=16),
    }
    rows = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_exp4_pair)(seed, ang, fm, clfs[fm])
        for fm in ["innov_only", "cog_only", "airspeed_only", "full_windcomp"]
        for ang in [0, 45, 90, 135, 180]
        for seed in range(20)
    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp4_angle_ablation.csv", index=False)
    print(f"Exp 4 finished in {time.time()-t0:.1f}s")
    print(df.groupby(["feature_mode", "angle_deg"])[["attack_tpr", "det_delay_s", "attack_rmse"]]
            .mean().round(2).to_string(), flush=True)


# =============================================================================
# Experiment 5: Wind Disturbance Stress Test (Uncompensated vs Wind-Compensated)
# =============================================================================
def _eval_exp5_pair(seed, ws, fmode, clf):
    gust = 0.25 + 0.05 * ws
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=ws, wind_gust_std=gust)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, v_pull=1.0)
    F, wh = extract_features_3d(s, feature_mode=fmode, return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    ben_fpr = float(np.mean(ps[45:g_a] >= 0.5))
    atk_tpr = float(np.mean(ps[g_a:g_e] >= 0.5))
    det_delay = float(np.argmax(ps[g_a:g_e] >= 0.5)) if np.any(ps[g_a:g_e] >= 0.5) else np.nan
    p_h, _, _ = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                  use_airdata_coasting=True, sigma_adr=1.0)
    err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
    return dict(
        seed=seed, wind_speed=ws, feature_mode=fmode,
        benign_fpr=ben_fpr, attack_tpr=atk_tpr, det_delay_s=det_delay,
        benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
    )


def run_exp5(clf_full):
    print("\n=== Running Exp 5: Wind Disturbance Stress Test (0-6 m/s) ===", flush=True)
    t0 = time.time()
    # Train uncomp_legacy under 0 m/s wind (as in original C3 draft) AND under multi-wind
    clf_uncomp_zero = build_detector("uncomp_legacy", n_train_seeds=16)
    rows = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_exp5_pair)(seed, ws, fm, clf_full if fm == "full_windcomp" else clf_uncomp_zero)
        for fm in ["uncomp_legacy", "full_windcomp"]
        for ws in [0.0, 2.0, 4.0, 6.0]
        for seed in range(20)
    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp5_wind_stress.csv", index=False)
    print(f"Exp 5 finished in {time.time()-t0:.1f}s")
    print(df.groupby(["feature_mode", "wind_speed"])[["benign_fpr", "attack_tpr", "benign_rmse", "attack_rmse"]]
            .mean().round(3).to_string(), flush=True)


# =============================================================================
# Experiment 6: Sensitivity Analysis (vel_gate_k, deadband, lambda_v)
# =============================================================================
def _eval_exp6_seed(seed, clf):
    rows = []
    for vp in [0.5, 1.0, 2.0]:
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
        s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
        F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
        ps = predict_probs_3d(clf, F, warmup_zero=45)
        i_a, i_e = s.i_attack, s.i_end
        g_a = s.g_attack
        # Sweep vel_gate_k
        for k in [2.5, 3.0, 4.0, 5.0, 6.0]:
            p_h, _, trc = run_eskf_strategy(
                s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                vel_gate_k=k, use_airdata_coasting=True, sigma_adr=1.0, record_trace=True
            )
            err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
            rows.append(dict(
                sweep="vel_gate_k", param=f"k={k:.1f}", seed=seed, pull=vp,
                benign_vg_rej_rate=float(np.mean(trc["vel_gated"][30:g_a])),
                benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
                attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
                post_err_360=float(err[-1]),
            ))
        # Sweep deadband (p_lo, p_hi) at pull=1.0 and 2.0
        if vp in (1.0, 2.0):
            for plo, phi in [(0.2, 0.8), (0.3, 0.9), (0.4, 0.95)]:
                p_h, _, _ = run_eskf_strategy(
                    s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                    p_lo=plo, p_hi=phi, use_airdata_coasting=True, sigma_adr=1.0
                )
                err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
                rows.append(dict(
                    sweep="deadband", param=f"[{plo:.1f},{phi:.2f}]", seed=seed, pull=vp,
                    benign_vg_rej_rate=np.nan,
                    benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
                    attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
                    post_err_360=float(err[-1]),
                ))
            for lv in [1e4, 1e6, 1e8]:
                p_h, _, _ = run_eskf_strategy(
                    s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                    lam_v=lv, use_airdata_coasting=True, sigma_adr=1.0
                )
                err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
                rows.append(dict(
                    sweep="lam_v", param=f"1e{int(np.log10(lv))}", seed=seed, pull=vp,
                    benign_vg_rej_rate=np.nan,
                    benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
                    attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
                    post_err_360=float(err[-1]),
                ))
    return rows


def run_exp6(clf):
    print("\n=== Running Exp 6: Hyperparameter Sensitivity (15 seeds) ===", flush=True)
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(delayed(_eval_exp6_seed)(sd, clf) for sd in range(15))
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp6_sensitivity.csv", index=False)
    print(f"Exp 6 finished in {time.time()-t0:.1f}s")
    print(df.groupby(["sweep", "param", "pull"])[["benign_vg_rej_rate", "attack_rmse", "post_err_360"]]
            .mean().round(3).to_string(), flush=True)


# =============================================================================
# Experiment 8: Computational Runtime Benchmark
# =============================================================================
def run_exp8(clf):
    print("\n=== Running Exp 8: Computational Runtime Benchmark ===", flush=True)
    tr = Trajectory3D(dt=DT, t_total=60.0, seed=0, wind_speed=2.0)
    s = Sensors3D(tr, seed=0)
    eskf = ESKF3D(tr.p[0], tr.v3[0], tr.q_bn[0], imu_cfg=s.imu_cfg)
    # Time 5000 IMU predict steps
    t0 = time.perf_counter()
    for i in range(1, 5001):
        eskf.predict(s.f_meas[i], s.omega_meas[i], DT)
    ms_predict = (time.perf_counter() - t0) * 1000.0 / 5000.0

    # Time 500 GNSS pos+vel updates
    t0 = time.perf_counter()
    for _ in range(500):
        eskf.update_gnss_pos(s.gnss_p[10], [6.25] * 3)
        eskf.update_gnss_vel(s.gnss_v[10], [0.01] * 3)
    ms_gnss = (time.perf_counter() - t0) * 1000.0 / 500.0

    # Time 500 single-epoch RF predict_proba calls (single-threaded n_jobs=1 for edge fairness)
    clf.set_params(n_jobs=1)
    F = extract_features_3d(s)
    t0 = time.perf_counter()
    for k in range(500):
        clf.predict_proba(F[k % len(F): (k % len(F)) + 1])
    ms_rf = (time.perf_counter() - t0) * 1000.0 / 500.0

    rt = pd.DataFrame([
        dict(component="ESKF_15state_predict_100Hz", ms_per_call=ms_predict, rate_hz=100, cpu_ms_per_sec=ms_predict * 100),
        dict(component="ESKF_GNSS_pos_vel_update_1Hz", ms_per_call=ms_gnss, rate_hz=1, cpu_ms_per_sec=ms_gnss),
        dict(component="RF_300trees_inference_1Hz_1core", ms_per_call=ms_rf, rate_hz=1, cpu_ms_per_sec=ms_rf),
    ])
    rt.to_csv(OUT / "exp8_runtime.csv", index=False)
    print(rt.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    t_all = time.time()
    clf_main = build_detector("full_windcomp", n_train_seeds=20)
    run_exp1(clf_main)
    run_exp2(clf_main)
    run_exp3(clf_main)
    run_exp4(clf_main)
    run_exp5(clf_main)
    run_exp6(clf_main)
    run_exp8(clf_main)
    print(f"\nALL SIMULATION BENCHMARKS COMPLETED in {time.time()-t_all:.1f}s!", flush=True)
