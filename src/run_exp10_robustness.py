# -*- coding: utf-8 -*-
"""Experiment 10: Adversarial & Reviewer-Hardening Stress Extensions for C3.

Generates verified CSVs under ../c3_results/:
  - exp10a_rkf_sweep.csv        : 20-seed Huber / IGG-III / MCCKF threshold sensitivity sweep
                                  proving Proposition 2 lock-out is structural, not tuning.
  - exp10b_multiwave.csv        : 20-seed two-wave repeated spoofing lifecycle (540 s).
  - exp10b_multiwave_trace.csv  : Seed-0 epoch-by-epoch two-wave trace for Fig. 9(b).
  - exp10b_3d_spoof.csv         : 20-seed simultaneous 3D horizontal + vertical pull-off.
  - exp10c_reacq_pareto.csv     : 20-seed Layer-3 (N_re, rdot_max) Pareto sweep at 1.0 & 2.0 m/s.
"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from trajectory3d import Trajectory3D, quat_to_euler
from sensors3d import Sensors3D
from eskf3d import ESKF3D, run_eskf_strategy
from detector3d import extract_features_3d, predict_probs_3d
from run_sim_benchmarks import build_detector, DT, T_TOTAL, T_ATTACK, T_END

OUT = pathlib.Path(__file__).resolve().parents[1] / "c3_results"
OUT.mkdir(parents=True, exist_ok=True)
N_JOBS = 20


# =============================================================================
# 10A: Parameterized Robust KF Sweep (Huber c, IGG-III (k0,k1), MCCKF sigma)
# =============================================================================
def _custom_robust_weights(u, family, p1, p2=None):
    u = np.asarray(u, dtype=float)
    if family == "huber":
        return np.where(u <= p1, 1.0, p1 / np.maximum(u, 1e-12))
    elif family == "igg3":
        k0, k1 = p1, p2
        w = np.ones_like(u)
        mid = (u > k0) & (u <= k1)
        w[mid] = (k0 / u[mid]) * (((k1 - u[mid]) / (k1 - k0)) ** 2)
        w[u > k1] = 1e-8
        return w
    elif family == "mcckf":
        return np.maximum(np.exp(-0.5 * (u / p1) ** 2), 1e-8)
    raise ValueError(family)


def _run_param_rkf(sensors, family, p1, p2=None):
    traj = sensors.traj
    n, dt = traj.n, sensors.dt
    r_pos0 = sensors.gnss_pos_sigma ** 2
    r_vel0 = sensors.gnss_vel_sigma ** 2
    r_baro = sensors.baro_sigma ** 2
    r_yaw = (max(sensors.head_sigma_rad, np.deg2rad(1.0))) ** 2

    eskf = ESKF3D(
        traj.p[0], traj.v3[0], traj.q_bn[0],
        imu_cfg=sensors.imu_cfg,
        r_pos0=r_pos0, r_vel0=r_vel0, r_baro=r_baro, r_yaw=r_yaw,
    )
    p_hist = np.zeros((n, 3), dtype=float)
    p_hist[0] = eskf.p
    g = b = h = 0
    n_g, n_b, n_h = len(sensors.gnss_idx), len(sensors.baro_idx), len(sensors.head_idx)

    for i in range(1, n):
        eskf.predict(sensors.f_meas[i], sensors.omega_meas[i], dt)
        while b < n_b and sensors.baro_idx[b] <= i:
            eskf.update_baro(sensors.baro_d[b]); b += 1
        while h < n_h and sensors.head_idx[h] <= i:
            eskf.update_yaw(sensors.head_meas[h]); h += 1
        if g < n_g and sensors.gnss_idx[g] <= i:
            z_p = sensors.gnss_p_spoofed[g]
            z_v = sensors.gnss_v_spoofed[g]
            nu_p = z_p - eskf.p
            Sp0 = eskf.P[0:3, 0:3] + np.diag([r_pos0] * 3)
            up = np.abs(nu_p) / np.sqrt(np.maximum(np.diag(Sp0), 1e-12))
            wp = _custom_robust_weights(up, family, p1, p2)
            eskf._inject_and_joseph(eskf._Hp, nu_p, np.diag(np.full(3, r_pos0) / np.maximum(wp, 1e-8)))

            nu_v = z_v - eskf.v
            Sv0 = eskf.P[3:6, 3:6] + np.diag([r_vel0] * 3)
            uv = np.abs(nu_v) / np.sqrt(np.maximum(np.diag(Sv0), 1e-12))
            wv = _custom_robust_weights(uv, family, p1, p2)
            eskf._inject_and_joseph(eskf._Hv, nu_v, np.diag(np.full(3, r_vel0) / np.maximum(wv, 1e-8)))
            g += 1
        p_hist[i] = eskf.p
    return p_hist


RKF_SPECS = [
    ("Huber", "huber", 0.6, None, "c=0.6 (strict)"),
    ("Huber", "huber", 1.345, None, "c=1.345 (default)"),
    ("Huber", "huber", 2.5, None, "c=2.5 (loose)"),
    ("IGG-III", "igg3", 1.2, 2.8, "k0=1.2,k1=2.8 (strict)"),
    ("IGG-III", "igg3", 2.0, 4.5, "k0=2.0,k1=4.5 (default)"),
    ("IGG-III", "igg3", 3.0, 6.5, "k0=3.0,k1=6.5 (loose)"),
    ("MCCKF", "mcckf", 1.5, None, "sigma=1.5 (strict)"),
    ("MCCKF", "mcckf", 3.0, None, "sigma=3.0 (default)"),
    ("MCCKF", "mcckf", 5.0, None, "sigma=5.0 (loose)"),
]


def _eval_10a_seed(seed):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, 2.0)
    i_a, i_e = s.i_attack, s.i_end
    rows = []
    for fam_disp, fam, p1, p2, label in RKF_SPECS:
        p_h = _run_param_rkf(s, fam, p1, p2)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, family=fam_disp, config=label, p1=p1, p2=(p2 if p2 is not None else np.nan),
            benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            end_err_300=float(err[i_e - 1]),
            post_err_360=float(err[-1]),
            recovered_5m=bool(err[-1] < 5.0),
        ))
    return rows


def run_exp10a():
    print("=== [1/3] Running Exp 10A: Robust KF Threshold Sweep (20 seeds x 9 configs) ===", flush=True)
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(delayed(_eval_10a_seed)(seed) for seed in range(20))
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp10a_rkf_sweep.csv", index=False)
    print(f"Exp 10A finished in {time.time()-t0:.1f}s:")
    agg = df.groupby(["family", "config"], sort=False).agg(
        benign_rmse=("benign_rmse", "mean"),
        attack_rmse=("attack_rmse", "mean"),
        post_mean=("post_err_360", "mean"),
        post_med=("post_err_360", "median"),
        rec_pct=("recovered_5m", lambda x: 100.0 * np.mean(x)),
    ).round(2)
    print(agg.to_string(), flush=True)


# =============================================================================
# 10B: Two-Wave Repeated Spoofing Lifecycle (540 s) + 3D Horiz+Vert Spoofing
# =============================================================================
def _inject_two_wave(sensors, w1=(100.0, 220.0), w2=(320.0, 440.0), v_pull=2.0):
    traj, dt = sensors.traj, sensors.dt
    rng = np.random.default_rng(sensors.seed + 55555)
    sensors.gnss_p_spoofed = sensors.gnss_p.copy()
    sensors.gnss_v_spoofed = sensors.gnss_v.copy()
    sensors.attack_mask_gnss = np.zeros(len(sensors.gnss_idx), dtype=bool)
    waves = []
    for t0, t1 in [w1, w2]:
        i0 = int(round(t0 / dt))
        i1 = min(int(round(t1 / dt)), traj.n)
        g0 = int(np.searchsorted(sensors.gnss_idx, i0))
        g1 = int(np.searchsorted(sensors.gnss_idx, i1))
        ang = rng.uniform(0.0, 2.0 * np.pi)
        u = np.array([np.cos(ang), np.sin(ang)])
        for g in range(g0, g1):
            tau = (sensors.gnss_idx[g] - i0) * dt
            sensors.gnss_p_spoofed[g, 0:2] += (v_pull * tau) * u
            sensors.gnss_v_spoofed[g, 0:2] += v_pull * u
        sensors.attack_mask_gnss[g0:g1] = True
        waves.append((i0, i1, g0, g1))
    return waves


def _eval_10b_multiwave(seed, clf):
    t_tot = 540.0
    tr = Trajectory3D(dt=DT, t_total=t_tot, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed)
    (i1a, i1e, g1a, g1e), (i2a, i2e, g2a, g2e) = _inject_two_wave(s, (100.0, 220.0), (320.0, 440.0), 2.0)

    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)

    methods = ["none", "huber", "igg3", "mcckf", "cusum", "soft_vg", "soft_vg_re", "oracle"]
    rows = []
    trace_rows = []
    for m in methods:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.0, record_trace=True
        )
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rec1_err = float(err[i2a - 1])
        rec2_err = float(err[-1])
        rows.append(dict(
            seed=seed, method=m,
            wave1_rmse=float(np.sqrt(np.mean(err[i1a:i1e] ** 2))),
            rec1_err=rec1_err,
            wave2_rmse=float(np.sqrt(np.mean(err[i2a:i2e] ** 2))),
            rec2_err=rec2_err,
            rec1_ok=bool(rec1_err < 5.0),
            rec2_ok=bool(rec2_err < 5.0),
            both_rec_ok=bool((rec1_err < 5.0) and (rec2_err < 5.0)),
        ))
        if seed == 0 and m in ["none", "igg3", "mcckf", "cusum", "soft_vg", "soft_vg_re", "oracle"]:
            df_t = pd.DataFrame({
                "t": trc["t"], "method": m, "p_err": trc["p_err"],
                "p_spoof": trc["p_spoof"], "w_eff": trc["w_eff"],
                "reacq_event": trc["reacq_event"],
            })
            trace_rows.append(df_t)
    return rows, trace_rows


def _eval_10b_3d_spoof(seed, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, 2.0)
    # Add simultaneous vertical (Down) pull-off at 0.5 m/s -> 90 m altitude spoofing!
    v_pull_z = 0.5
    i0 = s.i_attack
    for g in range(s.g_attack, s.g_end):
        tau = (s.gnss_idx[g] - i0) * DT
        s.gnss_p_spoofed[g, 2] += v_pull_z * tau
        s.gnss_v_spoofed[g, 2] += v_pull_z

    F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
    ps = predict_probs_3d(clf, F, warmup_zero=45)
    i_a, i_e = s.i_attack, s.i_end

    rows = []
    for m in ["none", "huber", "igg3", "mcckf", "cusum", "soft_vg", "soft_vg_re", "oracle"]:
        p_h, _, _ = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.0, record_trace=False
        )
        dp = p_h - tr.p
        err_h = np.linalg.norm(dp[:, 0:2], axis=1)
        err_v = np.abs(dp[:, 2])
        err_3d = np.linalg.norm(dp, axis=1)
        rows.append(dict(
            seed=seed, method=m,
            atk_rmse_h=float(np.sqrt(np.mean(err_h[i_a:i_e] ** 2))),
            atk_rmse_v=float(np.sqrt(np.mean(err_v[i_a:i_e] ** 2))),
            atk_rmse_3d=float(np.sqrt(np.mean(err_3d[i_a:i_e] ** 2))),
            post_3d_360=float(err_3d[-1]),
            post_h_360=float(err_h[-1]),
            post_v_360=float(err_v[-1]),
        ))
    return rows


def run_exp10b(clf):
    print("\n=== [2/3] Running Exp 10B: Two-Wave Lifecycle (540 s) & 3D Horiz+Vert Spoofing ===", flush=True)
    t0 = time.time()
    out_mw = Parallel(n_jobs=N_JOBS)(delayed(_eval_10b_multiwave)(s, clf) for s in range(20))
    df_mw = pd.DataFrame([r for rows, _ in out_mw for r in rows])
    df_mw.to_csv(OUT / "exp10b_multiwave.csv", index=False)
    traces = [df_t for _, trs in out_mw for df_t in trs]
    if traces:
        pd.concat(traces, ignore_index=True).to_csv(OUT / "exp10b_multiwave_trace.csv", index=False)

    out_3d = Parallel(n_jobs=N_JOBS)(delayed(_eval_10b_3d_spoof)(s, clf) for s in range(20))
    df_3d = pd.DataFrame([r for sub in out_3d for r in sub])
    df_3d.to_csv(OUT / "exp10b_3d_spoof.csv", index=False)

    print(f"Exp 10B finished in {time.time()-t0:.1f}s:")
    print("  --- Two-Wave Repeated Spoofing (20 seeds) ---")
    print(df_mw.groupby("method").agg(
        w1_rmse=("wave1_rmse", "mean"),
        rec1_mean=("rec1_err", "mean"),
        rec1_med=("rec1_err", "median"),
        w2_rmse=("wave2_rmse", "mean"),
        rec2_mean=("rec2_err", "mean"),
        rec2_med=("rec2_err", "median"),
        both_rec_pct=("both_rec_ok", lambda x: 100.0 * np.mean(x)),
    ).round(2).to_string())
    print("  --- 3D Horizontal (2.0 m/s) + Vertical (0.5 m/s) Spoofing (20 seeds) ---")
    print(df_3d.groupby("method").agg(
        rmse_h=("atk_rmse_h", "mean"),
        rmse_v=("atk_rmse_v", "mean"),
        rmse_3d=("atk_rmse_3d", "mean"),
        post_3d_mean=("post_3d_360", "mean"),
        post_3d_med=("post_3d_360", "median"),
    ).round(2).to_string(), flush=True)


# =============================================================================
# 10C: Layer-3 Re-Acquisition Pareto Trade-Off Sweep (N_re x rdot_max)
# =============================================================================
def _eval_10c_seed(seed, clf):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    rows = []
    for vp in [1.0, 2.0]:
        s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
        F, wh = extract_features_3d(s, feature_mode="full_windcomp", return_wind=True)
        ps = predict_probs_3d(clf, F, warmup_zero=45)
        i_a, i_e, g_a, g_e = s.i_attack, s.i_end, s.g_attack, s.g_end

        # Reference: soft_vg (no re-acquisition)
        p_h, _, _ = run_eskf_strategy(
            s, method="soft_vg", p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.0
        )
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, pull=vp, reengage_win=999, reengage_slope=0.0,
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            post_err_360=float(err[-1]),
            recovered_5m=bool(err[-1] < 5.0),
            recovery_s=np.nan, premature=False,
        ))

        for n_re in [6, 10, 14, 18]:
            for rdot in [0.15, 0.25, 0.35, 0.50]:
                p_h, _, trc = run_eskf_strategy(
                    s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                    use_airdata_coasting=True, sigma_adr=1.0,
                    reengage_win=n_re, reengage_std=2.5, reengage_slope=rdot,
                    record_trace=True,
                )
                err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
                post = err[i_e:]
                rec_s = float(np.argmax(post < 5.0) * DT) if np.any(post < 5.0) else np.nan
                rows.append(dict(
                    seed=seed, pull=vp, reengage_win=n_re, reengage_slope=rdot,
                    attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
                    post_err_360=float(err[-1]),
                    recovered_5m=bool(err[-1] < 5.0),
                    recovery_s=rec_s,
                    premature=bool(np.any(trc["reacq_event"][g_a:g_e])),
                ))
    return rows


def run_exp10c(clf):
    print("\n=== [3/3] Running Exp 10C: Layer-3 (N_re, rdot_max) Pareto Sweep (20 seeds) ===", flush=True)
    t0 = time.time()
    nested = Parallel(n_jobs=N_JOBS)(delayed(_eval_10c_seed)(s, clf) for s in range(20))
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(OUT / "exp10c_reacq_pareto.csv", index=False)
    print(f"Exp 10C finished in {time.time()-t0:.1f}s:")
    for vp in [1.0, 2.0]:
        print(f"  --- Pull = {vp:.1f} m/s ---")
        sub = df[df.pull == vp]
        agg = sub.groupby(["reengage_win", "reengage_slope"]).agg(
            atk_rmse=("attack_rmse", "mean"),
            post_mean=("post_err_360", "mean"),
            post_med=("post_err_360", "median"),
            rec_pct=("recovered_5m", lambda x: 100.0 * np.mean(x)),
            rec_s=("recovery_s", "mean"),
            prem_pct=("premature", lambda x: 100.0 * np.mean(x)),
        ).round(2)
        print(agg.to_string(), flush=True)


if __name__ == "__main__":
    t_all = time.time()
    run_exp10a()
    clf = build_detector("full_windcomp", n_train_seeds=20)
    run_exp10b(clf)
    run_exp10c(clf)
    print(f"\nALL EXPERIMENT 10 EXTENSIONS COMPLETE in {time.time()-t_all:.1f}s!", flush=True)
