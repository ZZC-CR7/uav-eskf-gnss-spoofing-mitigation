# -*- coding: utf-8 -*-
"""Surgical v2 Benchmark Expansion:
  1) Exact matched-seed Maximum Correntropy Criterion KF (mcckf) across:
     - Exp 1 (30 seeds x 4 step pulls + paired stats)
     - Exp 2 trace (Consumer MEMS + ADR seed=0)
     - Exp 3 (20 seeds x 3 smooth ramps)
     - Exp 7 (Real Pixhawk 6X: 24 trials x 5 conditions + lap_080 showcase + paired stats)
  2) Exp 9A: Classifier Backbone & Embedded Pruning Ablation (Sim + Real Pixhawk 6X)
     LogReg, MLP, HistGradientBoosting, RF_50_d8 (embedded), RF_300_d12 (default)
  3) Exp 9B: Benign Non-Stationary Physical Wind-Shear Stress Test (0-3.0 m/s, 20 seeds)
  4) Exp 9C: Real Pixhawk 6X Zero-Prior Online Causal Pitot Self-Calibration Ablation
"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from trajectory3d import Trajectory3D
from sensors3d import Sensors3D
from eskf3d import run_eskf_strategy
from detector3d import extract_features_3d, train_rf_detector, predict_probs_3d, ema_smooth
from real_idf_loader import load_idf_lap
from run_sim_benchmarks import build_detector, _gen_train_seed, DT, T_TOTAL, T_ATTACK, T_END, PULLS
from run_real_pixhawk import (
    BASE as IDF_BASE, TRAIN_LAPS, TEST_LAPS, T_ATK as REAL_T_ATK, T_END as REAL_T_END,
    CAL_EPOCHS, calibrate_airframe_pitot_scale, _gen_real_train,
)

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
N_JOBS = 20


# =============================================================================
# 1. Exact Matched-Seed MCCKF Additions (Exps 1, 2 trace, 3, 7)
# =============================================================================
def _mcckf_exp1(seed, vp):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
    p_h, _, trc = run_eskf_strategy(s, method="mcckf", use_airdata_coasting=True,
                                    sigma_adr=1.0, record_trace=True)
    err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
    i_a, i_e, g_a, g_e = s.i_attack, s.i_end, s.g_attack, s.g_end
    post = err[i_e:]
    rec_s = float(np.argmax(post < 5.0) * DT) if np.any(post < 5.0) else np.nan
    return dict(
        seed=seed, pull=vp, method="mcckf",
        benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
        attack_max=float(np.max(err[i_a:i_e])),
        end_err_300=float(err[i_e - 1]),
        post_err_360=float(err[-1]),
        recovery_s=rec_s,
        det_delay_s=np.nan, attack_tpr=np.nan, fa_05_s=0, fa_03_s=0,
        max_ba_err=float(trc["ba_err"][g_a:g_e].max()),
        max_tilt_deg=float(trc["tilt_err_deg"][g_a:g_e].max()),
        max_dw=0.0, premature_reacq=False, post_reacq=False,
    )


def _mcckf_exp3(seed, ap):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_ramp_pulloff(T_ATTACK, T_END, a_pull=ap, v_cap=2.0)
    p_h, _, trc = run_eskf_strategy(s, method="mcckf", use_airdata_coasting=True,
                                    sigma_adr=1.0, record_trace=True)
    err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
    i_a, i_e, g_a, g_e = s.i_attack, s.i_end, s.g_attack, s.g_end
    return dict(
        seed=seed, a_pull=ap, method="mcckf",
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
        end_err_300=float(err[i_e - 1]),
        post_err_360=float(err[-1]),
        det_delay_s=np.nan,
        vg_triggers_atk=int(np.sum(trc["vel_gated"][g_a:g_e])),
    )


def _mcckf_exp7(lap_path, k_air, atk_spec, trial_idx):
    cond_name, atk_type, param = atk_spec
    s = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    seed_val = 1000 + trial_idx * 37
    if atk_type == "step":
        s.inject_step_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, v_pull=param, seed=seed_val)
    else:
        s.inject_ramp_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, a_pull=param, v_cap=2.0, seed=seed_val)
    p_h, _, _ = run_eskf_strategy(s, method="mcckf", use_airdata_coasting=True,
                                  sigma_adr=1.2, record_trace=True)
    err = np.linalg.norm(p_h[:, 0:2] - s.traj.p[:, 0:2], axis=1)
    i_a, i_e = s.i_attack, s.i_end
    post = err[i_e:]
    rec_s = float(np.argmax(post < 6.0) * s.dt) if np.any(post < 6.0) else np.nan
    return dict(
        lap=lap_path.name, condition=cond_name, attack_type=atk_type,
        param=param, trial=trial_idx, method="mcckf",
        benign_rmse=float(np.sqrt(np.mean(err[2000:i_a] ** 2))),
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
        attack_max=float(np.max(err[i_a:i_e])),
        end_err=float(err[i_e - 1]),
        post_end_err=float(err[-1]),
        recovery_s=rec_s, det_delay_s=np.nan, attack_tpr=np.nan, fa_05_s=0,
    )


def run_mcckf_additions():
    print("=== [1/4] Running matched-seed MCCKF across Exps 1, 2-trace, 3, and 7 ===", flush=True)
    t0 = time.time()

    # Exp 1
    rows1 = Parallel(n_jobs=N_JOBS)(delayed(_mcckf_exp1)(s, vp) for s in range(30) for vp in PULLS)
    df1 = pd.read_csv(OUT / "exp1_main_mc.csv")
    df1 = pd.concat([df1[df1.method != "mcckf"], pd.DataFrame(rows1)], ignore_index=True)
    df1.to_csv(OUT / "exp1_main_mc.csv", index=False)

    # Update exp1_stats.csv with mcckf
    stat_rows = []
    for vp in PULLS:
        piv = df1[df1.pull == vp].pivot(index="seed", columns="method", values="attack_rmse")
        for ref_m in ["none", "igg3", "mcckf", "hard_vg", "hard_novg", "oracle"]:
            for tgt_m in ["soft_vg", "soft_vg_re"]:
                diff = piv[tgt_m] - piv[ref_m]
                t_st, p_t = stats.ttest_rel(piv[tgt_m], piv[ref_m])
                try:
                    _, p_w = stats.wilcoxon(diff)
                except Exception:
                    p_w = np.nan
                ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
                stat_rows.append(dict(
                    pull=vp, target=tgt_m, baseline=ref_m,
                    mean_diff=float(diff.mean()), std_diff=float(diff.std(ddof=1)),
                    ci95_lo=float(ci[0]), ci95_hi=float(ci[1]),
                    t_stat=float(t_st), p_ttest=float(p_t), p_wilcoxon=float(p_w),
                ))
    pd.DataFrame(stat_rows).to_csv(OUT / "exp1_stats.csv", index=False)

    # Exp 2 ADR trace (seed=0)
    tr0 = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=0, wind_speed=2.0, wind_gust_std=0.35)
    s0 = Sensors3D(tr0, seed=0, imu_grade="mems_consumer").inject_step_pulloff(T_ATTACK, T_END, 2.0)
    _, _, trc0 = run_eskf_strategy(s0, method="mcckf", use_airdata_coasting=True, sigma_adr=1.0, record_trace=True)
    df_t0 = pd.DataFrame(trc0); df_t0["method"] = "mcckf"
    t2 = pd.read_csv(OUT / "exp2_trace_adr_mems.csv")
    pd.concat([t2[t2.method != "mcckf"], df_t0], ignore_index=True).to_csv(OUT / "exp2_trace_adr_mems.csv", index=False)

    # Exp 3
    rows3 = Parallel(n_jobs=N_JOBS)(delayed(_mcckf_exp3)(s, ap) for s in range(20) for ap in [0.02, 0.05, 0.10])
    df3 = pd.read_csv(OUT / "exp3_ramp_pulloff.csv")
    df3 = pd.concat([df3[df3.method != "mcckf"], pd.DataFrame(rows3)], ignore_index=True)
    df3.to_csv(OUT / "exp3_ramp_pulloff.csv", index=False)

    # Exp 7 Real Pixhawk 6X
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    specs = [("step_0.5", "step", 0.5), ("step_1.0", "step", 1.0),
             ("step_2.0", "step", 2.0), ("step_3.0", "step", 3.0), ("ramp_0.05", "ramp", 0.05)]
    rows7 = Parallel(n_jobs=12)(
        delayed(_mcckf_exp7)(lp, k_air, sp, ti)
        for sp in specs for lp in TEST_LAPS for ti in range(3)
    )
    df7 = pd.read_csv(OUT / "exp7_real_pixhawk.csv")
    df7 = pd.concat([df7[df7.method != "mcckf"], pd.DataFrame(rows7)], ignore_index=True)
    df7.to_csv(OUT / "exp7_real_pixhawk.csv", index=False)

    # Update exp7_real_stats.csv with mcckf
    s7 = []
    for cond_name, _, _ in specs:
        sub = df7[df7.condition == cond_name].copy()
        sub["uid"] = sub["lap"] + "_" + sub["trial"].astype(str)
        piv = sub.pivot(index="uid", columns="method", values="attack_rmse")
        for ref_m in ["none", "igg3", "mcckf", "hard_vg", "oracle"]:
            diff = piv["soft_vg_re"] - piv[ref_m]
            t_st, p_t = stats.ttest_rel(piv["soft_vg_re"], piv[ref_m])
            try:
                _, p_w = stats.wilcoxon(diff)
            except Exception:
                p_w = np.nan
            s7.append(dict(
                condition=cond_name, baseline=ref_m,
                mean_diff=float(diff.mean()), std_diff=float(diff.std(ddof=1)),
                t_stat=float(t_st), p_ttest=float(p_t), p_wilcoxon=float(p_w),
            ))
    pd.DataFrame(s7).to_csv(OUT / "exp7_real_stats.csv", index=False)

    # Exp 7 lap_080 showcase
    s_show = load_idf_lap(IDF_BASE / "lap_080", cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    s_show.inject_step_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, v_pull=2.0, seed=1000)
    p_h, _, trc_s = run_eskf_strategy(s_show, method="mcckf", use_airdata_coasting=True, sigma_adr=1.2, record_trace=True)
    sh = pd.read_csv(OUT / "exp7_real_showcase_lap080.csv")
    sh["mcckf_N"] = p_h[s_show.gnss_idx, 0]
    sh["mcckf_E"] = p_h[s_show.gnss_idx, 1]
    sh["mcckf_err"] = trc_s["p_err"]
    sh["mcckf_w"] = trc_s["w_eff"]
    sh.to_csv(OUT / "exp7_real_showcase_lap080.csv", index=False)

    print(f"MCCKF added in {time.time()-t0:.1f}s:")
    print("  Sim Exp1 MCCKF:", df1[df1.method=="mcckf"].groupby("pull")[["attack_rmse","post_err_360"]].mean().round(2).to_dict())
    print("  Sim Exp3 MCCKF:", df3[df3.method=="mcckf"].groupby("a_pull")[["attack_rmse","post_err_360"]].mean().round(2).to_dict())
    print("  Real Exp7 MCCKF:", df7[df7.method=="mcckf"].groupby("condition")[["attack_rmse","post_end_err"]].mean().round(2).to_dict())


# =============================================================================
# 2. Experiment 9A: Classifier Backbone & Embedded Complexity Ablation
# =============================================================================
def _prepare_xy(flist, warmup_drop=45, flush_drop=20):
    Fs, ys = [], []
    for F, y in flist:
        mask = np.ones(len(y), dtype=bool)
        mask[:warmup_drop] = False
        if flush_drop > 0 and np.any(y == 1):
            ge = int(np.flatnonzero(y == 1)[-1]) + 1
            mask[ge:min(len(y), ge + flush_drop)] = False
        Fs.append(F[mask]); ys.append(y[mask])
    return np.vstack(Fs), np.concatenate(ys)


def _make_models(real_weight=False):
    cw = {0: 3.0, 1: 1.0} if real_weight else None
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight=cw, random_state=42)),
        "MLP_64_32": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42)),
        "HistGB": HistGradientBoostingClassifier(max_iter=150, max_depth=8, min_samples_leaf=20, random_state=42),
        "RF_50_d8": RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=-1, class_weight=cw),
        "RF_300_d12": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=15, random_state=42, n_jobs=-1, class_weight=cw),
    }


def _sim_eval_cache(seed):
    tr_b = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed + 500, wind_speed=2.0, wind_gust_std=0.35)
    s_b = Sensors3D(tr_b, seed=seed + 500)
    F_b = extract_features_3d(s_b)
    tr_a = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s_a1 = Sensors3D(tr_a, seed=seed).inject_step_pulloff(T_ATTACK, T_END, 1.0)
    F_a1, wh_a1 = extract_features_3d(s_a1, return_wind=True)
    s_a2 = Sensors3D(tr_a, seed=seed).inject_step_pulloff(T_ATTACK, T_END, 2.0)
    F_a2, wh_a2 = extract_features_3d(s_a2, return_wind=True)
    return (F_b, s_a1, F_a1, wh_a1, s_a2, F_a2, wh_a2)


def run_exp9a():
    print("\n=== [2/4] Running Exp 9A: Classifier Backbone & Embedded Pruning (Sim + Real) ===", flush=True)
    t0 = time.time()
    # --- Simulation training & eval ---
    tr_nested = Parallel(n_jobs=N_JOBS)(delayed(_gen_train_seed)(seed) for seed in range(100, 120))
    X_tr, y_tr = _prepare_xy([x for sub in tr_nested for x in sub], warmup_drop=45, flush_drop=20)
    sim_cache = Parallel(n_jobs=N_JOBS)(delayed(_sim_eval_cache)(s) for s in range(20))

    # --- Real Pixhawk 6X training & eval ---
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    r_tr_nested = Parallel(n_jobs=8)(delayed(_gen_real_train)(lp, k_air) for lp in TRAIN_LAPS)
    Xr_tr, yr_tr = _prepare_xy([x for sub in r_tr_nested for x in sub], warmup_drop=CAL_EPOCHS, flush_drop=20)

    real_cache = []
    for lp in TEST_LAPS:
        sb = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
        Fb = extract_features_3d(sb, cal_epochs=CAL_EPOCHS); Fb[:, 9] = 0.0
        s2_list, s3_list = [], []
        for ti in range(3):
            seed_val = 1000 + ti * 37
            s2 = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
            s2.inject_step_pulloff(REAL_T_ATK, REAL_T_END, 2.0, seed=seed_val)
            F2, wh2 = extract_features_3d(s2, cal_epochs=CAL_EPOCHS, return_wind=True); F2[:, 9] = 0.0
            s2_list.append((s2, F2, wh2))
            s3 = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
            s3.inject_step_pulloff(REAL_T_ATK, REAL_T_END, 3.0, seed=seed_val)
            F3, wh3 = extract_features_3d(s3, cal_epochs=CAL_EPOCHS, return_wind=True); F3[:, 9] = 0.0
            s3_list.append((s3, F3, wh3))
        real_cache.append((Fb, s2_list, s3_list))

    rows = []
    # Benchmark on Simulation
    sim_models = _make_models(real_weight=False)
    sample_x = X_tr[:1]
    for name, mdl in sim_models.items():
        mdl.fit(X_tr, y_tr)
        # Single-core latency timing (200 calls)
        if hasattr(mdl, "n_jobs"):
            mdl.set_params(n_jobs=1)
        t_s = time.perf_counter()
        for _ in range(200):
            mdl.predict_proba(sample_x)
        inf_ms = (time.perf_counter() - t_s) * 1000.0 / 200.0

        y_true_all, y_score_all, fprs, rmse1s, rmse2s = [], [], [], [], []
        for Fb, s1, F1, wh1, s2, F2, wh2 in sim_cache:
            ps_b = predict_probs_3d(mdl, Fb, warmup_zero=45)
            fprs.append(float(np.mean(ps_b[45:] >= 0.5)))
            y_true_all.append(np.zeros(len(ps_b) - 45))
            y_score_all.append(ps_b[45:])
            for s_a, F_a, wh_a, bucket in [(s1, F1, wh1, rmse1s), (s2, F2, wh2, rmse2s)]:
                ps_a = predict_probs_3d(mdl, F_a, warmup_zero=45)
                y_true_all.append(s_a.attack_mask_gnss[s_a.g_attack:s_a.g_end].astype(int))
                y_score_all.append(ps_a[s_a.g_attack:s_a.g_end])
                p_h, _, _ = run_eskf_strategy(s_a, method="soft_vg_re", p_spoof_gnss=ps_a,
                                              w_hat_gnss=wh_a, use_airdata_coasting=True, sigma_adr=1.0)
                err = np.linalg.norm(p_h[:, 0:2] - s_a.traj.p[:, 0:2], axis=1)
                bucket.append(float(np.sqrt(np.mean(err[s_a.i_attack:s_a.i_end] ** 2))))
        auc = float(roc_auc_score(np.concatenate(y_true_all), np.concatenate(y_score_all)))
        rows.append(dict(
            domain="sim_3d", model=name, roc_auc=auc,
            benign_fpr_pct=float(np.mean(fprs) * 100.0),
            rmse_mid=float(np.mean(rmse1s)), rmse_hi=float(np.mean(rmse2s)),
            infer_ms=inf_ms,
        ))

    # Benchmark on Unseen Real Pixhawk 6X
    real_models = _make_models(real_weight=True)
    sw_real = np.where(yr_tr == 0, 3.0, 1.0)
    for name, mdl in real_models.items():
        if name == "HistGB":
            mdl.fit(Xr_tr, yr_tr, sample_weight=sw_real)
        elif name == "MLP_64_32":
            # Balance classes for MLP via benign upsampling matching 3x weight
            idx0 = np.flatnonzero(yr_tr == 0)
            idx1 = np.flatnonzero(yr_tr == 1)
            idx_bal = np.concatenate([idx0, idx0, idx0, idx1])
            mdl.fit(Xr_tr[idx_bal], yr_tr[idx_bal])
        else:
            mdl.fit(Xr_tr, yr_tr)
        if hasattr(mdl, "n_jobs"):
            mdl.set_params(n_jobs=1)
        t_s = time.perf_counter()
        for _ in range(200):
            mdl.predict_proba(Xr_tr[:1])
        inf_ms = (time.perf_counter() - t_s) * 1000.0 / 200.0

        y_true_all, y_score_all, fprs, rmse2s, rmse3s = [], [], [], [], []
        for Fb, s2_list, s3_list in real_cache:
            ps_b = predict_probs_3d(mdl, Fb, warmup_zero=CAL_EPOCHS)
            fprs.append(float(np.mean(ps_b[CAL_EPOCHS:] >= 0.5)))
            y_true_all.append(np.zeros(len(ps_b) - CAL_EPOCHS))
            y_score_all.append(ps_b[CAL_EPOCHS:])
            for lst, bucket in [(s2_list, rmse2s), (s3_list, rmse3s)]:
                for s_a, F_a, wh_a in lst:
                    ps_a = predict_probs_3d(mdl, F_a, warmup_zero=CAL_EPOCHS)
                    y_true_all.append(s_a.attack_mask_gnss[s_a.g_attack:s_a.g_end].astype(int))
                    y_score_all.append(ps_a[s_a.g_attack:s_a.g_end])
                    p_h, _, _ = run_eskf_strategy(s_a, method="soft_vg_re", p_spoof_gnss=ps_a,
                                                  w_hat_gnss=wh_a, use_airdata_coasting=True,
                                                  sigma_adr=1.2, reengage_win=8, reengage_std=3.0)
                    err = np.linalg.norm(p_h[:, 0:2] - s_a.traj.p[:, 0:2], axis=1)
                    bucket.append(float(np.sqrt(np.mean(err[s_a.i_attack:s_a.i_end] ** 2))))
        auc = float(roc_auc_score(np.concatenate(y_true_all), np.concatenate(y_score_all)))
        rows.append(dict(
            domain="real_pixhawk", model=name, roc_auc=auc,
            benign_fpr_pct=float(np.mean(fprs) * 100.0),
            rmse_mid=float(np.mean(rmse2s)), rmse_hi=float(np.mean(rmse3s)),
            infer_ms=inf_ms,
        ))

    df9a = pd.DataFrame(rows)
    df9a.to_csv(OUT / "exp9a_classifiers.csv", index=False)
    print(f"Exp 9A finished in {time.time()-t0:.1f}s:")
    print(df9a.round(3).to_string(index=False), flush=True)
    return sim_models["RF_300_d12"]


# =============================================================================
# 3. Experiment 9B: Benign Non-Stationary Physical Wind-Shear Stress Test
# =============================================================================
def _eval_wind_shear(seed, dw, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed + 700, wind_speed=2.0,
                      wind_gust_std=0.35, wind_shear_step=dw, wind_shear_t=180.0, wind_shear_dur=15.0)
    s = Sensors3D(tr, seed=seed + 700)
    F, wh = extract_features_3d(s, return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    post_fpr = float(np.mean(ps[180:] >= 0.5))
    out = dict(seed=seed, shear_ms=dw, post_shear_fpr=post_fpr)
    for m in ["none", "soft_vg", "soft_vg_re"]:
        p_h, _, trc = run_eskf_strategy(s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
                                        use_airdata_coasting=True, sigma_adr=1.0, record_trace=True)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        out[f"rmse_{m}"] = float(np.sqrt(np.mean(err[18000:] ** 2)))
        if m == "soft_vg_re":
            out["vg_rej_post"] = float(np.mean(trc["vel_gated"][180:]))
    return out


def run_exp9b(clf_full):
    print("\n=== [3/4] Running Exp 9B: Benign Physical Wind-Shear Stress Test (20 seeds) ===", flush=True)
    t0 = time.time()
    rows = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_wind_shear)(s, dw, clf_full)
        for dw in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0] for s in range(20)
    )
    df9b = pd.DataFrame(rows)
    df9b.to_csv(OUT / "exp9b_wind_shear.csv", index=False)
    print(f"Exp 9B finished in {time.time()-t0:.1f}s:")
    print(df9b.groupby("shear_ms")[["post_shear_fpr", "vg_rej_post", "rmse_none", "rmse_soft_vg", "rmse_soft_vg_re"]].mean().round(3).to_string(), flush=True)


# =============================================================================
# 4. Experiment 9C: Real Pixhawk 6X Online Causal Pitot Self-Calibration Ablation
# =============================================================================
def _eval_online_pitot(lap_path, clf_real, k_fixed):
    rows = []
    for mode, kf in [("train_cal_k", k_fixed), ("online_self_cal", None)]:
        # Benign
        sb = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=kf)
        Fb, whb = extract_features_3d(sb, cal_epochs=CAL_EPOCHS, return_wind=True); Fb[:, 9] = 0.0
        psb = predict_probs_3d(clf_real, Fb, warmup_zero=CAL_EPOCHS)
        pb, _, _ = run_eskf_strategy(sb, method="soft_vg_re", p_spoof_gnss=psb, w_hat_gnss=whb,
                                     use_airdata_coasting=True, sigma_adr=1.2, reengage_win=8, reengage_std=3.0)
        ben_rmse = float(np.sqrt(np.mean(np.linalg.norm(pb[2000:, 0:2] - sb.traj.p[2000:, 0:2], axis=1) ** 2)))
        ben_fpr = float(np.mean(psb[CAL_EPOCHS:] >= 0.5))
        # Step 2.0 and Step 3.0 (3 directions each)
        r2s, r3s = [], []
        for vp, bucket in [(2.0, r2s), (3.0, r3s)]:
            for ti in range(3):
                sa = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=kf)
                sa.inject_step_pulloff(REAL_T_ATK, REAL_T_END, vp, seed=1000 + ti * 37)
                Fa, wha = extract_features_3d(sa, cal_epochs=CAL_EPOCHS, return_wind=True); Fa[:, 9] = 0.0
                psa = predict_probs_3d(clf_real, Fa, warmup_zero=CAL_EPOCHS)
                pa, _, _ = run_eskf_strategy(sa, method="soft_vg_re", p_spoof_gnss=psa, w_hat_gnss=wha,
                                             use_airdata_coasting=True, sigma_adr=1.2, reengage_win=8, reengage_std=3.0)
                err = np.linalg.norm(pa[:, 0:2] - sa.traj.p[:, 0:2], axis=1)
                bucket.append(float(np.sqrt(np.mean(err[sa.i_attack:sa.i_end] ** 2))))
        rows.append(dict(
            lap=lap_path.name, mode=mode, k_est=float(sb.pitot_scale_cal),
            benign_fpr=ben_fpr, benign_rmse=ben_rmse,
            rmse_step2=float(np.mean(r2s)), rmse_step3=float(np.mean(r3s)),
        ))
    return rows


def run_exp9c():
    print("\n=== [4/4] Running Exp 9C: Real Pixhawk 6X Online Self-Calibrated Pitot Ablation ===", flush=True)
    t0 = time.time()
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    nested_tr = Parallel(n_jobs=8)(delayed(_gen_real_train)(lp, k_air) for lp in TRAIN_LAPS)
    clf_real = train_rf_detector([x for sub in nested_tr for x in sub],
                                 warmup_drop=CAL_EPOCHS, flush_drop=20,
                                 class_weight={0: 3.0, 1: 1.0})
    res = Parallel(n_jobs=8)(delayed(_eval_online_pitot)(lp, clf_real, k_air) for lp in TEST_LAPS)
    df9c = pd.DataFrame([r for sub in res for r in sub])
    df9c.to_csv(OUT / "exp9c_online_pitot.csv", index=False)
    print(f"Exp 9C finished in {time.time()-t0:.1f}s:")
    print(df9c.groupby("mode")[["k_est", "benign_fpr", "benign_rmse", "rmse_step2", "rmse_step3"]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    T0 = time.time()
    run_mcckf_additions()
    clf_full = run_exp9a()
    run_exp9b(clf_full)
    run_exp9c()
    print(f"\nALL v2 BENCHMARK EXPANSIONS COMPLETE in {time.time()-T0:.1f}s!", flush=True)
