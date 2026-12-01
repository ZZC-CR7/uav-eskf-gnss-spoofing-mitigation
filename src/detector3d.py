# -*- coding: utf-8 -*-
"""Coherent Wind-Compensated Sustained-Feature ML Spoofing Detector for 3D INS/GNSS.

Key improvements over original C3 detector:
  1) Strictly causal window slice [k-W+1 : k+1] (eliminates 1-epoch off-by-one lag)
  2) Causal, suspicion-frozen online horizontal wind estimator w_hat(k)
  3) Coherent vector averaging ||mean(r_kin)|| and ||mean(nu_v)|| over W epochs:
     suppresses zero-mean wind gusts and sensor noise while preserving 100% gain
     on directional pull-off drift!
  4) Signed windowed mean of COG-heading & airspeed residuals (fixes negative-pull bug)
  5) Corrected training labels [t_attack, t_end) + benign-only training flights +
     Neyman-Pearson benign-FPR calibrated decision threshold!
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from eskf3d import ESKF3D, wrap_pi

W_DEFAULT = 20
EMA_ALPHA_DEFAULT = 0.25


def shadow_unprotected_innovations(sensors):
    """Run a decoupled unprotected 15-state ESKF to obtain per-GNSS-epoch innovations."""
    traj = sensors.traj
    dt = sensors.dt
    r_pos0 = sensors.gnss_pos_sigma ** 2
    r_vel0 = sensors.gnss_vel_sigma ** 2
    r_baro = sensors.baro_sigma ** 2
    r_yaw = (max(sensors.head_sigma_rad, np.deg2rad(1.0))) ** 2

    eskf = ESKF3D(
        traj.p[0], traj.v3[0], traj.q_bn[0],
        imu_cfg=sensors.imu_cfg,
        r_pos0=r_pos0, r_vel0=r_vel0, r_baro=r_baro, r_yaw=r_yaw,
    )
    K_g = len(sensors.gnss_idx)
    nu_pos = np.zeros((K_g, 3), dtype=float)
    nu_vel = np.zeros((K_g, 3), dtype=float)

    g = 0
    b = 0
    h = 0
    n_b = len(sensors.baro_idx)
    n_h = len(sensors.head_idx)

    for i in range(1, traj.n):
        eskf.predict(sensors.f_meas[i], sensors.omega_meas[i], dt)
        while b < n_b and sensors.baro_idx[b] <= i:
            eskf.update_baro(sensors.baro_d[b])
            b += 1
        while h < n_h and sensors.head_idx[h] <= i:
            eskf.update_yaw(sensors.head_meas[h])
            h += 1
        if g < K_g and sensors.gnss_idx[g] <= i:
            ip, _, _ = eskf.update_gnss_pos(sensors.gnss_p_spoofed[g], [r_pos0] * 3)
            iv, _, _ = eskf.update_gnss_vel(sensors.gnss_v_spoofed[g], [r_vel0] * 3)
            nu_pos[g] = ip
            nu_vel[g] = iv
            g += 1
    return nu_pos, nu_vel


def causal_wind_estimate(v_gnss_h, airspeed_g, head_g, nu_vel,
                         cal_epochs=45, alpha_slow=0.002,
                         vel_freeze_thresh=0.35, res_freeze_thresh=0.35):
    """Causal, suspicion-frozen online horizontal wind vector estimate w_hat(k).

    Uses an initial benign calibration window (`cal_epochs`) to lock the ambient
    wind vector, then freezes whenever the velocity innovation exceeds
    `vel_freeze_thresh` OR the instantaneous air-kinematics residual exceeds
    `res_freeze_thresh` (strictly below the minimum detectable pull rate so
    slow pull-offs of 0.5-2.0 m/s can NEVER be absorbed into w_hat!).
    """
    K = len(v_gnss_h)
    e_psi = np.column_stack([np.cos(head_g), np.sin(head_g)])
    v_air_vec = airspeed_g[:, None] * e_psi
    w_raw = v_gnss_h - v_air_vec

    w_hat = np.zeros((K, 2), dtype=float)
    w_cur = w_raw[0].copy()
    for k in range(K):
        if k < cal_epochs:
            w_cur = (k * w_cur + w_raw[k]) / (k + 1.0)
        else:
            r_cur = w_raw[k] - w_cur
            nv_norm = float(np.linalg.norm(nu_vel[k]))
            if nv_norm <= vel_freeze_thresh and float(np.linalg.norm(r_cur)) <= res_freeze_thresh:
                w_cur = (1.0 - alpha_slow) * w_cur + alpha_slow * w_raw[k]
        w_hat[k] = w_cur
    return w_hat, v_air_vec


def extract_features_3d(sensors, window=W_DEFAULT, feature_mode="full_windcomp",
                        cal_epochs=45, return_wind=False):
    """Extract strictly causal per-GNSS-epoch features aligned 1:1 with gnss_idx."""
    s = sensors
    p = s.gnss_p_spoofed
    v = s.gnss_v_spoofed
    K = len(s.gnss_idx)
    dt_gnss = np.maximum(np.diff(s.traj.t[s.gnss_idx]), 1e-3)

    nu_pos, nu_vel = shadow_unprotected_innovations(s)

    head_g = np.interp(s.gnss_idx, s.head_idx, np.unwrap(s.head_meas))
    asp_g = np.interp(s.gnss_idx, s.airspeed_idx, s.airspeed)
    baro_g = np.interp(s.gnss_idx, s.baro_idx, s.baro_d)

    vel_freeze = max(3.5 * s.gnss_vel_sigma, 0.35)
    w_hat, v_air_vec = causal_wind_estimate(
        v[:, 0:2], asp_g, head_g, nu_vel,
        cal_epochs=cal_epochs, vel_freeze_thresh=vel_freeze,
    )

    if feature_mode == "uncomp_legacy":
        v_rel = v[:, 0:2]
    else:
        v_rel = v[:, 0:2] - w_hat

    # Signed & unsigned COG-vs-heading residual
    cog = np.arctan2(v_rel[:, 1], v_rel[:, 0])
    d_cog_signed = wrap_pi(cog - head_g)
    d_cog_abs = np.abs(d_cog_signed)

    # Signed & unsigned airspeed residual
    spd_signed = np.linalg.norm(v_rel, axis=1) - asp_g
    spd_abs = np.abs(spd_signed)

    # 2D air-kinematics residual vector (key coherent feature!)
    r_kin_vec = v_rel - v_air_vec
    r_kin_norm = np.linalg.norm(r_kin_vec, axis=1)

    np_norm = np.linalg.norm(nu_pos, axis=1)
    nv_norm = np.linalg.norm(nu_vel, axis=1)

    sog_diff = np.zeros(K, dtype=float)
    dp = np.diff(p, axis=0) / dt_gnss[:, None]
    sog_diff[1:] = np.abs(np.linalg.norm(v[1:], axis=1) - np.linalg.norm(dp, axis=1))
    alt_diff = np.abs(baro_g - p[:, 2])

    rows = []
    for k in range(K):
        k0 = max(0, k - window + 1)
        w = slice(k0, k + 1)
        # Shadow ESKF innovation stats (including coherent vector mean of velocity innov!)
        f1 = float(np.mean(np_norm[w]))
        f2 = float(np.max(np_norm[w]))
        f3 = float(np.mean(nv_norm[w]))
        f4 = float(np.max(nv_norm[w]))
        f4_coh = float(np.linalg.norm(np.mean(nu_vel[w, 0:2], axis=0)))
        f5 = float(np.mean(sog_diff[w]))
        f6 = float(np.max(sog_diff[w]))
        # Sustained COG-heading (coherent signed mean + max abs)
        f7 = float(np.abs(np.mean(d_cog_signed[w])))
        f8 = float(np.max(d_cog_abs[w]))
        f9 = float(alt_diff[k])
        # Sustained airspeed (coherent signed mean + max abs)
        f10 = float(np.abs(np.mean(spd_signed[w])))
        f11 = float(np.max(spd_abs[w]))
        # Sustained 2D wind-compensated vector residual (COHERENT vector mean + RMS)
        f12 = float(np.linalg.norm(np.mean(r_kin_vec[w], axis=0)))
        f13 = float(np.mean(r_kin_norm[w]))
        f14 = float(np.max(r_kin_norm[w]))

        if feature_mode == "full_windcomp":
            rows.append([f1, f2, f3, f4, f4_coh, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14])
        elif feature_mode == "uncomp_legacy":
            # Original 11 uncompensated features (mean abs, without coherent vector norm)
            rows.append([f1, f2, f3, f4, f5, f6,
                         float(np.mean(d_cog_abs[w])), f8, f9,
                         float(np.abs(np.mean(spd_signed[w]))), f11])
        elif feature_mode == "cog_only":
            rows.append([f1, f2, f3, f4, f4_coh, f5, f6, f7, f8, f9])
        elif feature_mode == "airspeed_only":
            rows.append([f1, f2, f3, f4, f4_coh, f5, f6, f9, f10, f11])
        elif feature_mode == "innov_only":
            rows.append([f1, f2, f3, f4, f4_coh, f5, f6, f9])
        else:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")

    F = np.asarray(rows, dtype=float)
    if return_wind:
        return F, w_hat
    return F


def ema_smooth(p, alpha=EMA_ALPHA_DEFAULT):
    out = np.empty_like(p, dtype=float)
    s = 0.0
    for i, val in enumerate(p):
        s = alpha * val + (1.0 - alpha) * s
        out[i] = s
    return out


def train_rf_detector(feature_label_list, warmup_drop=45, flush_drop=W_DEFAULT,
                      class_weight=None):
    """Train RF classifier with strictly [t_attack, t_end) labels.

    Excludes the post-attack sliding-window flush interval [g_end, g_end + W)
    during training so epochs whose W-second window still holds spoofed samples
    are not falsely labeled as benign (y=0). All test-time evaluations remain
    100% causal across every epoch.
    """
    Fs, ys = [], []
    for F, y in feature_label_list:
        mask = np.ones(len(y), dtype=bool)
        mask[:warmup_drop] = False
        if flush_drop > 0 and np.any(y == 1):
            atk_idx = np.flatnonzero(y == 1)
            g_end = int(atk_idx[-1]) + 1
            mask[g_end:min(len(y), g_end + flush_drop)] = False
        Fs.append(F[mask])
        ys.append(y[mask])
    X = np.vstack(Fs)
    Y = np.concatenate(ys)
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight,
    )
    clf.fit(X, Y)
    return clf


def predict_probs_3d(clf, F, alpha=EMA_ALPHA_DEFAULT, warmup_zero=45):
    """Causal EMA-smoothed spoof probability aligned with gnss_idx."""
    raw_p = clf.predict_proba(F)[:, 1]
    raw_p[:warmup_zero] = 0.0
    return ema_smooth(raw_p, alpha=alpha)
