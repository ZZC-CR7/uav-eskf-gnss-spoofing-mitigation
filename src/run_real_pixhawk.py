# -*- coding: utf-8 -*-
"""Experiment 7: Real Outdoor Fixed-Wing UAV Hardware Validation on IDF_DS
(Holybro Pixhawk 6X / PX4, Universitat Politecnica de Valencia,
DOI: 10.5281/zenodo.16992976).

Strict cross-session / unseen-flight split (ZERO leakage):
  - Train laps (8): lap_001, lap_002, lap_003, lap_004, lap_020, lap_021, lap_040, lap_041
  - Test laps  (8): lap_050, lap_051, lap_060, lap_061, lap_070, lap_071, lap_080, lap_081

Evaluates:
  - 8 unseen benign-only real flights (real-hardware benign FPR & tracking RMSE)
  - 8 unseen test laps x 3 random pull directions = 24 real-flight trials per condition:
      * Step pull-off: v_pull in {0.5, 1.0, 2.0} m/s (t = 75..195 s)
      * Smooth-ramp pull-off: a_pull = 0.05 m/s^2 (cap 2.0 m/s, zero-shot!)
  - All 10 methods (none, nis, huber, igg3, cusum, hard_novg, hard_vg, soft_vg, soft_vg_re, oracle)
  - Saves full showcase trajectory & time-series trace on lap_080 for Fig. 7.
"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

from real_idf_loader import load_idf_lap
from eskf3d import run_eskf_strategy
from detector3d import extract_features_3d, train_rf_detector, predict_probs_3d

ROOT = pathlib.Path(__file__).resolve().parents[1]
_CANDS = [ROOT / "data" / "idf_pixhawk", ROOT.parent / "c3_realdata" / "idf_pixhawk"]
BASE = next((p for p in _CANDS if (p / "lap_050").exists()), _CANDS[0])
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_LAPS = [BASE / f"lap_{k:03d}" for k in [1, 2, 3, 4, 20, 21, 40, 41]]
TEST_LAPS = [BASE / f"lap_{k:03d}" for k in [50, 51, 60, 61, 70, 71, 80, 81]]
METHODS = ["none", "nis", "huber", "igg3", "mcckf", "cusum",
           "hard_novg", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]
T_ATK = 75.0
T_END = 195.0
CAL_EPOCHS = 60
N_JOBS = 16


def calibrate_airframe_pitot_scale(train_laps):
    """Calibrate single airframe Pitot scale strictly from benign training flights."""
    scales = []
    for lap in train_laps:
        asp = pd.read_csv(lap / "airspeed_0.csv")
        aw = pd.read_csv(lap / "airspeed_wind_0.csv")
        lp = pd.read_csv(lap / "vehicle_local_position_0.csv")
        t_a = asp["timestamp"].to_numpy()
        vn = np.interp(t_a, lp["timestamp"], lp["vx"])
        ve = np.interp(t_a, lp["timestamp"], lp["vy"])
        wn = np.interp(t_a, aw["timestamp"], aw["windspeed_north"])
        we = np.interp(t_a, aw["timestamp"], aw["windspeed_east"])
        tas = asp["true_airspeed_m_s"].to_numpy()
        scales.append(np.median(np.hypot(vn - wn, ve - we) / np.maximum(tas, 1.0)))
    return float(np.median(scales))


def _gen_real_train(lap_path, k_air):
    out = []
    # Full benign-only flights (5 copies + Neyman-Pearson class_weight={0:3.0, 1:1.0}
    # keeps real-world outdoor benign FPR ~3% despite ~1.5 m/s spatial wind/sideslip variation)
    sb = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    Fb = extract_features_3d(sb, cal_epochs=CAL_EPOCHS)
    # Mask out baro-altitude drift column (col 9, index 9) on real flights so RF cannot
    # exploit slow QNH/temperature baro drift as a flight-time proxy!
    Fb[:, 9] = 0.0
    for _ in range(5):
        out.append((Fb, sb.attack_mask_gnss.astype(int)))
    # Step pull-offs with RANDOMIZED onset times across the circuit & directions
    # Train on detectable outdoor pull rates [1.0, 2.0, 3.0] m/s (0.5 m/s held out as sub-noise test)
    onsets = [65.0, 95.0, 125.0]
    for i_vp, vp in enumerate([1.0, 2.0, 3.0]):
        for d_idx, t_on in enumerate(onsets):
            s = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
            t_off = min(t_on + 95.0, float(s.traj.t[-1]) - 15.0)
            s.inject_step_pulloff(t_attack=t_on, t_end=t_off, v_pull=vp,
                                  seed=i_vp * 100 + d_idx * 17)
            F = extract_features_3d(s, cal_epochs=CAL_EPOCHS)
            F[:, 9] = 0.0
            out.append((F, s.attack_mask_gnss.astype(int)))
    return out


def _eval_real_benign(lap_path, k_air, clf):
    s = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True)
    F[:, 9] = 0.0
    ps = predict_probs_3d(clf, F, warmup_zero=CAL_EPOCHS)
    n_eval = len(ps) - CAL_EPOCHS
    fa_05 = int(np.sum(ps[CAL_EPOCHS:] >= 0.5))
    fa_03 = int(np.sum(ps[CAL_EPOCHS:] >= 0.3))
    out = dict(
        lap=lap_path.name, duration_s=float(s.traj.t[-1]),
        wind_cal_n=float(s.wind_cal[0]), wind_cal_e=float(s.wind_cal[1]),
        n_eval=n_eval, fa_05=fa_05, fa_03=fa_03,
        fpr_05=fa_05 / max(n_eval, 1), fpr_03=fa_03 / max(n_eval, 1),
    )
    for m in ["none", "soft_vg_re"]:
        p_h, _, _ = run_eskf_strategy(s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
                                      use_airdata_coasting=True, sigma_adr=1.2,
                                      reengage_win=8, reengage_std=3.0)
        err = np.linalg.norm(p_h[:, 0:2] - s.traj.p[:, 0:2], axis=1)
        out[f"rmse_{m}"] = float(np.sqrt(np.mean(err[2000:] ** 2)))
    return out


def _eval_real_trial(lap_path, k_air, clf, atk_spec, trial_idx):
    cond_name, atk_type, param = atk_spec
    s = load_idf_lap(lap_path, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    seed_val = 1000 + trial_idx * 37
    if atk_type == "step":
        s.inject_step_pulloff(t_attack=T_ATK, t_end=T_END, v_pull=param, seed=seed_val)
    else:
        s.inject_ramp_pulloff(t_attack=T_ATK, t_end=T_END, a_pull=param, v_cap=2.0, seed=seed_val)

    F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True)
    F[:, 9] = 0.0
    ps = predict_probs_3d(clf, F, warmup_zero=CAL_EPOCHS)
    g_a, g_e = s.g_attack, s.g_end
    i_a, i_e = s.i_attack, s.i_end
    fa_05 = int(np.sum(ps[CAL_EPOCHS:g_a] >= 0.5))
    atk_ps = ps[g_a:g_e]
    det_delay = float(np.argmax(atk_ps >= 0.5)) if np.any(atk_ps >= 0.5) else np.nan
    atk_tpr = float(np.mean(atk_ps >= 0.5))

    rows = []
    for m in METHODS:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.2,
            reengage_win=8, reengage_std=3.0, record_trace=True,
        )
        err = np.linalg.norm(p_h[:, 0:2] - s.traj.p[:, 0:2], axis=1)
        post = err[i_e:]
        rec_s = float(np.argmax(post < 6.0) * s.dt) if np.any(post < 6.0) else np.nan
        rows.append(dict(
            lap=lap_path.name, condition=cond_name, attack_type=atk_type,
            param=param, trial=trial_idx, method=m,
            benign_rmse=float(np.sqrt(np.mean(err[2000:i_a] ** 2))),
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            attack_max=float(np.max(err[i_a:i_e])),
            end_err=float(err[i_e - 1]),
            post_end_err=float(err[-1]),
            recovery_s=rec_s,
            det_delay_s=det_delay,
            attack_tpr=atk_tpr,
            fa_05_s=fa_05,
        ))
    return rows


def main():
    t0 = time.time()
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    print(f"=== Exp 7: Real Pixhawk 6X (IDF_DS) | Airframe Pitot scale k={k_air:.4f} ===", flush=True)

    nested_tr = Parallel(n_jobs=8)(delayed(_gen_real_train)(lp, k_air) for lp in TRAIN_LAPS)
    tr_data = [x for sub in nested_tr for x in sub]
    # Neyman-Pearson low-FPR weighting calibrated for real outdoor wind/sideslip variance
    clf = train_rf_detector(tr_data, warmup_drop=CAL_EPOCHS, flush_drop=20,
                            class_weight={0: 3.0, 1: 1.0})
    print(f"Trained cross-session real-flight RF on 8 train laps ({len(tr_data)} sequences) in {time.time()-t0:.1f}s", flush=True)

    # 1) Unseen benign-only real flights
    ben_rows = Parallel(n_jobs=8)(delayed(_eval_real_benign)(lp, k_air, clf) for lp in TEST_LAPS)
    df_ben = pd.DataFrame(ben_rows)
    df_ben.to_csv(OUT / "exp7_real_benign.csv", index=False)
    print("\n--- Unseen Real Benign Flights (8 laps) ---")
    print(df_ben[["lap", "duration_s", "fa_05", "fpr_05", "rmse_none", "rmse_soft_vg_re"]].round(3).to_string(index=False))

    # 2) Unseen attacked real flights (8 laps x 3 directions = 24 trials per condition)
    specs = [
        ("step_0.5", "step", 0.5),
        ("step_1.0", "step", 1.0),
        ("step_2.0", "step", 2.0),
        ("step_3.0", "step", 3.0),
        ("ramp_0.05", "ramp", 0.05),
    ]
    nested_ev = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_real_trial)(lp, k_air, clf, sp, tr_i)
        for sp in specs for lp in TEST_LAPS for tr_i in range(3)
    )
    df = pd.DataFrame([r for sub in nested_ev for r in sub])
    df.to_csv(OUT / "exp7_real_pixhawk.csv", index=False)

    # Paired stats on real Pixhawk 6X flights
    srows = []
    for cond_name, _, _ in specs:
        sub = df[df.condition == cond_name].copy()
        sub["uid"] = sub["lap"] + "_" + sub["trial"].astype(str)
        piv = sub.pivot(index="uid", columns="method", values="attack_rmse")
        for ref_m in ["none", "igg3", "hard_vg", "oracle"]:
            diff = piv["soft_vg_re"] - piv[ref_m]
            t_st, p_t = stats.ttest_rel(piv["soft_vg_re"], piv[ref_m])
            try:
                _, p_w = stats.wilcoxon(diff)
            except Exception:
                p_w = np.nan
            srows.append(dict(
                condition=cond_name, baseline=ref_m,
                mean_diff=float(diff.mean()), std_diff=float(diff.std(ddof=1)),
                t_stat=float(t_st), p_ttest=float(p_t), p_wilcoxon=float(p_w),
            ))
    pd.DataFrame(srows).to_csv(OUT / "exp7_real_stats.csv", index=False)

    print("\n--- Unseen Real Pixhawk 6X (24 trials = 8 laps x 3 dirs) ---")
    print(df.groupby(["condition", "method"])[["benign_rmse", "attack_rmse", "end_err", "post_end_err", "det_delay_s"]]
            .mean().round(2).to_string(), flush=True)

    # 3) Save full 2D trajectory & time-series showcase on unseen lap_080 (pull=2.0 m/s)
    s_show = load_idf_lap(BASE / "lap_080", cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    s_show.inject_step_pulloff(t_attack=T_ATK, t_end=T_END, v_pull=2.0, seed=1000)
    F_s, wh_s = extract_features_3d(s_show, cal_epochs=CAL_EPOCHS, return_wind=True)
    F_s[:, 9] = 0.0
    ps_s = predict_probs_3d(clf, F_s, warmup_zero=CAL_EPOCHS)
    gidx = s_show.gnss_idx
    show_dict = dict(
        t=s_show.traj.t[gidx],
        true_N=s_show.traj.p[gidx, 0],
        true_E=s_show.traj.p[gidx, 1],
        spoof_N=s_show.gnss_p_spoofed[:, 0],
        spoof_E=s_show.gnss_p_spoofed[:, 1],
        p_spoof=ps_s,
    )
    for m in ["none", "igg3", "hard_novg", "soft_vg", "soft_vg_re", "oracle"]:
        p_h, _, trc = run_eskf_strategy(
            s_show, method=m, p_spoof_gnss=ps_s, w_hat_gnss=wh_s,
            use_airdata_coasting=True, sigma_adr=1.2,
            reengage_win=8, reengage_std=3.0, record_trace=True,
        )
        show_dict[f"{m}_N"] = p_h[gidx, 0]
        show_dict[f"{m}_E"] = p_h[gidx, 1]
        show_dict[f"{m}_err"] = trc["p_err"]
        show_dict[f"{m}_w"] = trc["w_eff"]
    pd.DataFrame(show_dict).to_csv(OUT / "exp7_real_showcase_lap080.csv", index=False)
    print(f"\nExp 7 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
