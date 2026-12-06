# -*- coding: utf-8 -*-
"""Substantive Revision Ablations and Statistical Audits for Aerospace Systems (C3).

Runs all targeted empirical checks requested in the pre-submission audit without
overwriting existing main-benchmark CSVs (except synchronizing Exp 9A real-flight
classifier evaluation to all 3 pull directions per lap so Tables 7 and 8 match
identically):

  1) S1: EKF2-free online raw 3-axis magnetometer AHRS heading ablation
         (GNSS-free online heading propagation) on all 8 unseen Pixhawk 6X
         test laps (benign + 5 attack regimes x 3 directions = 120 trials).
  2) S4: True Chen et al. (2017, Automatica) fixed-point iterative MCKF
         (FP-MCKF) + equal-benign-FPR calibrated chi-squared NIS and CUSUM
         baselines on Exp 1 (30 seeds), Exp 3 (20 seeds), and Exp 7 (8 laps).
  3) S7: Full 2nd-order Taylor truncation (I + F*dt + 0.5*F^2*dt^2) plus
         Sola first-order global left-multiplicative attitude reset Jacobian
         G = I + 0.5*[dtheta]_x (Eq. 317) regression check vs sparse eskf3d.py.
  4) V2: Synchronize Exp 9A real-flight classifier backbone ablation to all 3
         pull directions per lap (24 injections, matching Exp 7 identically).
  5) S2: Flight-level (8 unseen laps, df=7) and 4-pair consecutive-lap
         clustering sensitivity (df=3) paired statistics (t-test, 95% CI,
         exact permutation test, Holm-Bonferroni adjusted p, bootstrap CI)
         for both PX4-Clean-Heading and Raw-Mag-AHRS Exp 7 results.
  6) S5 & S8: Layer-1 epoch-1 velocity-gate blocking probability under noise,
         flight-level benign false-mitigation / ADR takeover audit, and full
         end-to-end desktop runtime + memory profiling with hardware metadata.
"""
import os
import sys
import time
import platform
import tracemalloc
import pathlib
import itertools
import warnings

warnings.filterwarnings("ignore")

SRC_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from trajectory3d import Trajectory3D, G_NED, quat_to_rotmat, quat_to_euler, quat_mul, rotvec_to_quat
from sensors3d import Sensors3D
from eskf3d import ESKF3D, run_eskf_strategy, wrap_pi
from detector3d import extract_features_3d, train_rf_detector, predict_probs_3d
from real_idf_loader import load_idf_lap, R_EARTH
from run_sim_benchmarks import build_detector, DT, T_TOTAL, T_ATTACK, T_END, PULLS

ROOT = SRC_DIR.parents[0]
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Locate IDF_DS Pixhawk 6X logs (supports both github_release/data and sibling c3_realdata)
CANDIDATE_DATA = [
    ROOT / "data" / "idf_pixhawk",
    ROOT.parent / "c3_realdata" / "idf_pixhawk",
]
IDF_BASE = next((p for p in CANDIDATE_DATA if (p / "lap_050").exists()), CANDIDATE_DATA[0])
TRAIN_IDS = [1, 2, 3, 4, 20, 21, 40, 41]
TEST_IDS = [50, 51, 60, 61, 70, 71, 80, 81]
TRAIN_LAPS = [IDF_BASE / f"lap_{k:03d}" for k in TRAIN_IDS]
TEST_LAPS = [IDF_BASE / f"lap_{k:03d}" for k in TEST_IDS]
REAL_T_ATK = 75.0
REAL_T_END = 195.0
CAL_EPOCHS = 60
N_JOBS = min(20, os.cpu_count() or 4)


# =============================================================================
# Helper: Full 2nd-Order Taylor Phi + Sola (+0.5*[dtheta]_x) Reset ESKF (S7)
# and True Fixed-Point Iterative MCKF (Chen et al. 2017, Automatica) (for S4)
# =============================================================================
def _skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


class ESKF3DExact(ESKF3D):
    """Full 2nd-order Taylor truncation Phi = I + F*dt + 0.5*F^2*dt^2 and Sola Eq. (317) reset G = I + 0.5*[dtheta]_x."""

    def predict(self, f_meas, omega_meas, dt):
        f_b = f_meas - self.ba
        w_b = omega_meas - self.bg
        R_bn = quat_to_rotmat(self.q)
        f_n = R_bn @ f_b
        a_n = f_n + G_NED

        self.p += self.v * dt + 0.5 * a_n * (dt * dt)
        self.v += a_n * dt
        dq = rotvec_to_quat(w_b * dt)
        self.q = quat_mul(self.q, dq)
        self.q /= np.linalg.norm(self.q)

        phi_a = np.exp(-dt / self.tau_a)
        phi_g = np.exp(-dt / self.tau_g)
        self.ba *= phi_a
        self.bg *= phi_g

        # Full continuous-time error Jacobian F_c
        Fc = np.zeros((15, 15), dtype=float)
        Fc[0:3, 3:6] = np.eye(3)
        Fc[3:6, 6:9] = -_skew(f_n)
        Fc[3:6, 9:12] = -R_bn
        Fc[6:9, 12:15] = -R_bn
        Fc[9:12, 9:12] = -np.eye(3) / self.tau_a
        Fc[12:15, 12:15] = -np.eye(3) / self.tau_g

        Phi = self.I15 + Fc * dt + 0.5 * (Fc @ Fc) * (dt * dt)

        Q = self._Q
        qv = (self.sigma_a * dt) ** 2 + (1e-3 * dt) ** 2
        qp = (0.5 * self.sigma_a * dt * dt) ** 2
        qth = (self.sigma_g * dt) ** 2 + (1e-4 * dt) ** 2
        qba = self.q_ba_c * dt
        qbg = self.q_bg_c * dt
        Q[0, 0] = qp;   Q[1, 1] = qp;   Q[2, 2] = qp
        Q[3, 3] = qv;   Q[4, 4] = qv;   Q[5, 5] = qv
        Q[6, 6] = qth;  Q[7, 7] = qth;  Q[8, 8] = qth
        Q[9, 9] = qba;  Q[10, 10] = qba; Q[11, 11] = qba
        Q[12, 12] = qbg; Q[13, 13] = qbg; Q[14, 14] = qbg

        P = Phi @ self.P @ Phi.T + Q
        self.P = 0.5 * (P + P.T)

    def _inject_and_joseph(self, H, innov, R_mat):
        S = H @ self.P @ H.T + R_mat
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ innov

        self.p += dx[0:3]
        self.v += dx[3:6]
        dtheta = dx[6:9]
        if np.dot(dtheta, dtheta) > 1e-24:
            self.q = quat_mul(rotvec_to_quat(dtheta), self.q)
            self.q /= np.linalg.norm(self.q)
        self.ba += dx[9:12]
        self.bg += dx[12:15]

        IKH = self.I15 - K @ H
        P = IKH @ self.P @ IKH.T + K @ R_mat @ K.T

        # Sola global left-multiplicative attitude error-state reset Jacobian:
        # Exp(dtheta^+) = Exp(dtheta) Exp(-dtheta_hat) => G_theta = I + 0.5 * [dtheta_hat]_x
        # (Sola 2017, Sec. 7.3.3, Eq. (317))
        G = self.I15.copy()
        G[6:9, 6:9] = np.eye(3) + 0.5 * _skew(dtheta)
        P = G @ P @ G.T
        self.P = 0.5 * (P + P.T)
        return K, S


def _fp_mckf_update(eskf, H, innov, R0_diag, sigma=3.0, max_iter=10, tol=1e-4, eps=1e-8):
    """True Fixed-Point Iterative Maximum Correntropy Kalman Filter update
    (Chen et al., Automatica 76:70-77, 2017, DOI: 10.1016/j.automatica.2016.10.004).

    Iteratively solves the fixed-point equation weighting both prior state
    residuals e_p = B_p^{-1} dx and measurement residuals e_r = B_r^{-1}(nu - H dx)
    via Gaussian correntropy kernels with bandwidth `sigma`.
    """
    P_prior = 0.5 * (eskf.P + eskf.P.T)
    # Regularize slightly for guaranteed Cholesky stability
    eig_min = float(np.min(np.linalg.eigvalsh(P_prior)))
    if eig_min <= 1e-12:
        P_reg = P_prior + (1e-10 - eig_min) * eskf.I15
    else:
        P_reg = P_prior
    Bp = np.linalg.cholesky(P_reg)
    br = np.sqrt(np.maximum(R0_diag, 1e-12))
    R0 = np.diag(R0_diag)

    dx = np.zeros(15, dtype=float)
    K_final = np.zeros((15, len(innov)), dtype=float)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    for _ in range(max_iter):
        ep = np.linalg.solve(Bp, dx)
        er = (innov - H @ dx) / br
        cx = np.maximum(np.exp(-ep * ep * inv_2s2), eps)
        cy = np.maximum(np.exp(-er * er * inv_2s2), eps)

        # P_tilde = Bp @ diag(1/cx) @ Bp^T ; R_tilde = diag(R0 / cy)
        Bp_scaled = Bp / np.sqrt(cx)[None, :]
        P_tilde = Bp_scaled @ Bp_scaled.T
        R_tilde = np.diag(R0_diag / cy)

        S_tilde = H @ P_tilde @ H.T + R_tilde
        K = P_tilde @ H.T @ np.linalg.inv(S_tilde)
        dx_new = K @ innov
        K_final = K
        rel = float(np.linalg.norm(dx_new - dx)) / max(float(np.linalg.norm(dx)), 1e-6)
        dx = dx_new
        if rel < tol:
            break

    # Inject converged fixed-point error state
    eskf.p += dx[0:3]
    eskf.v += dx[3:6]
    dtheta = dx[6:9]
    if np.dot(dtheta, dtheta) > 1e-24:
        eskf.q = quat_mul(rotvec_to_quat(dtheta), eskf.q)
        eskf.q /= np.linalg.norm(eskf.q)
    eskf.ba += dx[9:12]
    eskf.bg += dx[12:15]

    # Chen et al. (2017) Eq. (27): Joseph covariance update with fixed-point gain
    IKH = eskf.I15 - K_final @ H
    P_post = IKH @ P_prior @ IKH.T + K_final @ R0 @ K_final.T
    eskf.P = 0.5 * (P_post + P_post.T)
    return innov


def run_custom_strategy(sensors, method, p_spoof_gnss=None, w_hat_gnss=None,
                        sigma_mcc=3.0, nis_chi2_gate=14.16, cusum_drift=12.0,
                        cusum_thresh=35.0, use_adr=True, sigma_adr=1.0,
                        reengage_win=10, reengage_std=2.5,
                        use_exact_eskf=False, init_from_gnss_ahrs=False,
                        q0_override=None):
    """Run extended S4/S7/S1 baselines on Sensors3D or RealSensorsAdapter."""
    traj = sensors.traj
    n = traj.n
    dt = sensors.dt

    r_pos0 = sensors.gnss_pos_sigma ** 2
    r_vel0 = sensors.gnss_vel_sigma ** 2
    r_baro = sensors.baro_sigma ** 2
    r_yaw = (max(sensors.head_sigma_rad, np.deg2rad(1.0))) ** 2
    r_adr = sigma_adr ** 2

    p0 = sensors.gnss_p[0] if init_from_gnss_ahrs else traj.p[0]
    v0 = sensors.gnss_v[0] if init_from_gnss_ahrs else traj.v3[0]
    q0 = q0_override if q0_override is not None else traj.q_bn[0]

    cls = ESKF3DExact if use_exact_eskf else ESKF3D
    eskf = cls(
        p0, v0, q0,
        imu_cfg=sensors.imu_cfg,
        r_pos0=r_pos0, r_vel0=r_vel0, r_baro=r_baro, r_yaw=r_yaw, r_adr=r_adr,
    )

    p_hist = np.zeros((n, 3), dtype=float)
    p_hist[0] = eskf.p

    head_g = np.interp(sensors.gnss_idx, sensors.head_idx, np.unwrap(sensors.head_meas))
    asp_g = np.interp(sensors.gnss_idx, sensors.airspeed_idx, sensors.airspeed)
    if w_hat_gnss is None:
        w_cur = np.zeros(2, dtype=float)
        w_hat_gnss = np.zeros((len(sensors.gnss_idx), 2), dtype=float)
        for k in range(len(sensors.gnss_idx)):
            v_air_v = asp_g[k] * np.array([np.cos(head_g[k]), np.sin(head_g[k])])
            w_raw = sensors.gnss_v_spoofed[k, 0:2] - v_air_v
            if k < 45:
                w_cur = (k * w_cur + w_raw) / (k + 1.0)
            w_hat_gnss[k] = w_cur

    g = b = h = 0
    n_g, n_b, n_h = len(sensors.gnss_idx), len(sensors.baro_idx), len(sensors.head_idx)
    cusum_stat = 0.0
    cusum_alarm = False
    nis_rej_epochs = 0

    for i in range(1, n):
        eskf.predict(sensors.f_meas[i], sensors.omega_meas[i], dt)
        while b < n_b and sensors.baro_idx[b] <= i:
            eskf.update_baro(sensors.baro_d[b])
            b += 1
        while h < n_h and sensors.head_idx[h] <= i:
            eskf.update_yaw(sensors.head_meas[h])
            h += 1

        if g < n_g and sensors.gnss_idx[g] <= i:
            z_p = sensors.gnss_p_spoofed[g]
            z_v = sensors.gnss_v_spoofed[g]
            nu_p_pre = z_p - eskf.p
            nu_v_pre = z_v - eskf.v
            z_v_adr = asp_g[g] * np.array([np.cos(head_g[g]), np.sin(head_g[g])]) + w_hat_gnss[g]
            is_coasting = False

            if method == "fp_mckf":
                _fp_mckf_update(eskf, eskf._Hp, z_p - eskf.p, np.full(3, r_pos0), sigma=sigma_mcc)
                _fp_mckf_update(eskf, eskf._Hv, z_v - eskf.v, np.full(3, r_vel0), sigma=sigma_mcc)

            elif method == "nis_chi2_eq":
                # Proper single-epoch 3-DOF chi-squared position+velocity gate calibrated to equal benign FPR
                Sp = eskf.P[0:3, 0:3] + np.diag([r_pos0] * 3)
                Sv = eskf.P[3:6, 3:6] + np.diag([r_vel0] * 3)
                d2_6 = float(nu_p_pre @ np.linalg.solve(Sp, nu_p_pre)
                             + nu_v_pre @ np.linalg.solve(Sv, nu_v_pre))
                if d2_6 > nis_chi2_gate:
                    nis_rej_epochs += 1
                    is_coasting = True
                else:
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    eskf.update_gnss_vel(z_v, [r_vel0] * 3)

            elif method == "cusum_eq_adr":
                Sp = eskf.P[0:3, 0:3] + np.diag([r_pos0] * 3)
                Sv = eskf.P[3:6, 3:6] + np.diag([r_vel0] * 3)
                d2 = float(nu_p_pre @ np.linalg.solve(Sp, nu_p_pre)
                           + nu_v_pre @ np.linalg.solve(Sv, nu_v_pre))
                cusum_stat = max(0.0, cusum_stat + (d2 - cusum_drift))
                if cusum_stat > cusum_thresh:
                    cusum_alarm = True
                if not cusum_alarm:
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                else:
                    is_coasting = True

            elif method in ("none", "igg3", "soft_vg_re", "oracle"):
                # Delegate through exact ESKF3DExact if use_exact_eskf else standard
                pass
            else:
                raise ValueError(f"Unknown custom method: {method}")

            if use_adr and is_coasting:
                eskf.update_airdata_vel(z_v_adr, r_adr=r_adr)
            g += 1

        p_hist[i] = eskf.p

    return p_hist, dict(nis_rej_epochs=nis_rej_epochs, cusum_alarm=cusum_alarm)


# =============================================================================
# 1. S1: EKF2-Free Online Raw-Magnetometer AHRS Heading Ablation
# =============================================================================
def _euler_to_quat(phi, theta, psi):
    cp, sp = np.cos(0.5 * phi), np.sin(0.5 * phi)
    ct, st = np.cos(0.5 * theta), np.sin(0.5 * theta)
    cy, sy = np.cos(0.5 * psi), np.sin(0.5 * psi)
    q = np.array([
        cp * ct * cy + sp * st * sy,
        sp * ct * cy - cp * st * sy,
        cp * st * cy + sp * ct * sy,
        cp * ct * sy - sp * st * cy,
    ], dtype=float)
    return q / np.linalg.norm(q)


def _compute_raw_mag_ahrs(lap_dir, decl_rad=0.0, pitot_scale=0.6896):
    """Compute online GNSS-free, EKF2-free attitude & heading solely from
    raw sensor_combined_0.csv (IMU), airspeed_0.csv (Pitot), and
    vehicle_magnetometer_0.csv (3-axis magnetometer).
    """
    s = load_idf_lap(lap_dir, cal_sec=CAL_EPOCHS, fixed_pitot_scale=pitot_scale)
    d = pathlib.Path(lap_dir)
    mag_df = pd.read_csv(d / "vehicle_magnetometer_0.csv")
    imu_df = pd.read_csv(d / "sensor_combined_0.csv")
    gps_df = pd.read_csv(d / "vehicle_gps_position_0.csv")
    lp_df = pd.read_csv(d / "vehicle_local_position_0.csv")
    att_df = pd.read_csv(d / "vehicle_attitude_0.csv")
    baro_df = pd.read_csv(d / "vehicle_air_data_0.csv")
    asp_df = pd.read_csv(d / "airspeed_0.csv")

    t0_us = max(
        imu_df["timestamp"].iloc[0], gps_df["timestamp"].iloc[0],
        lp_df["timestamp"].iloc[0], att_df["timestamp"].iloc[0],
        baro_df["timestamp"].iloc[0], asp_df["timestamp"].iloc[0],
    )
    t_us0 = float(imu_df[imu_df["timestamp"] >= t0_us]["timestamp"].iloc[0:2].mean())
    mag_t = (mag_df["timestamp"].to_numpy() - t_us0) * 1e-6
    m_vec = mag_df[["magnetometer_ga[0]", "magnetometer_ga[1]", "magnetometer_ga[2]"]].to_numpy()
    valid = (mag_t >= 0.0) & (mag_t <= s.traj.t[-1])
    mag_t, m_vec = mag_t[valid], m_vec[valid]
    mag_idx = np.clip(np.searchsorted(s.traj.t, mag_t), 0, s.traj.n - 1)

    # Pure IMU + raw mag initialization (ZERO PX4 attitude/heading!)
    f0 = s.f_meas[:50].mean(axis=0)
    phi = float(np.arctan2(-f0[1], -f0[2]))
    theta = float(np.arctan2(f0[0], np.hypot(f0[1], f0[2])))
    m0 = m_vec[0]
    mhx = m0[0] * np.cos(theta) + m0[1] * np.sin(phi) * np.sin(theta) + m0[2] * np.cos(phi) * np.sin(theta)
    mhy = m0[1] * np.cos(phi) - m0[2] * np.sin(phi)
    psi = float(wrap_pi(np.arctan2(-mhy, mhx) + decl_rad))
    q0_ahrs = _euler_to_quat(phi, theta, psi)

    asp_full = np.interp(s.traj.t, s.traj.t[s.airspeed_idx], s.airspeed)
    dt = s.dt
    psi_out = np.zeros(s.traj.n, dtype=float)
    mi, nm = 0, len(mag_idx)

    for i in range(s.traj.n):
        wx, wy, wz = s.omega_meas[i]
        cph, sph = np.cos(phi), np.sin(phi)
        cth, tth = np.cos(theta), np.tan(np.clip(theta, -1.2, 1.2))
        phi += (wx + (wy * sph + wz * cph) * tth) * dt
        theta += (wy * cph - wz * sph) * dt
        psi = float(wrap_pi(psi + ((wy * sph + wz * cph) / max(cth, 0.2)) * dt))

        # Airspeed-compensated centripetal gravity vector (ZERO GNSS!)
        va = asp_full[i]
        a_cent = np.array([0.0, wz * va, -wy * va])
        g_b = -(s.f_meas[i] - a_cent)
        gnorm = float(np.linalg.norm(g_b))
        if 7.0 < gnorm < 13.0:
            phi_acc = float(np.arctan2(g_b[1], g_b[2]))
            th_acc = float(np.arctan2(-g_b[0], np.hypot(g_b[1], g_b[2])))
            phi = float(wrap_pi(phi + 0.015 * wrap_pi(phi_acc - phi)))
            theta = float(np.clip(theta + 0.015 * (th_acc - theta), -1.2, 1.2))

        while mi < nm and mag_idx[mi] <= i:
            mv = m_vec[mi]
            mhx = mv[0] * np.cos(theta) + mv[1] * np.sin(phi) * np.sin(theta) + mv[2] * np.cos(phi) * np.sin(theta)
            mhy = mv[1] * np.cos(phi) - mv[2] * np.sin(phi)
            pm = float(wrap_pi(np.arctan2(-mhy, mhx) + decl_rad))
            psi = float(wrap_pi(psi + 0.15 * wrap_pi(pm - psi)))
            mi += 1

        psi_out[i] = psi

    # Replace head_meas with 10 Hz subsampled GNSS-free AHRS yaw & raise head_sigma to 4 deg
    s.head_meas = psi_out[s.head_idx].copy()
    s.head_sigma_rad = float(np.deg2rad(4.0))
    # Initialize ESKF start state from raw GPS + raw AHRS (ZERO PX4 EKF2 in filter!)
    s.traj.p0_raw = s.gnss_p[0].copy()
    s.traj.v0_raw = s.gnss_v[0].copy()
    s.traj.q0_raw = q0_ahrs
    yaw_err_deg = np.rad2deg(wrap_pi(psi_out - s.traj.psi))
    s.raw_mag_yaw_rms_deg = float(np.sqrt(np.mean(yaw_err_deg ** 2)))
    return s


def calibrate_gnss_free_train_params():
    """Calibrate BOTH Pitot scale k_air and airframe magnetic declination delta_mag
    strictly on the 8 training laps using ONLY raw GPS velocity, raw Pitot airspeed,
    and raw IMU+Mag AHRS (ZERO PX4 EKF2 files used!).
    """
    ks, decls = [], []
    for lp in TRAIN_LAPS:
        s0 = _compute_raw_mag_ahrs(lp, decl_rad=0.0, pitot_scale=1.0)
        psi_g = np.interp(s0.gnss_idx, s0.head_idx, np.unwrap(s0.head_meas))
        tas_g = np.interp(s0.gnss_idx, s0.airspeed_idx, s0.airspeed)
        vn, ve = s0.gnss_v[:, 0], s0.gnss_v[:, 1]
        # Linear least squares:
        # vn = a*(tas*cos(psi)) + b*(tas*sin(psi)) + wN
        # ve = a*(tas*sin(psi)) - b*(tas*cos(psi)) + wE
        # where a = k*cos(delta), b = -k*sin(delta) -> k = hypot(a,b), delta = atan2(-b, a)
        c_p, s_p = tas_g * np.cos(psi_g), tas_g * np.sin(psi_g)
        N = len(vn)
        A = np.vstack([
            np.column_stack([c_p, s_p, np.ones(N), np.zeros(N)]),
            np.column_stack([s_p, -c_p, np.zeros(N), np.ones(N)]),
        ])
        y = np.concatenate([vn, ve])
        a, b, _, _ = np.linalg.lstsq(A, y, rcond=None)[0]
        ks.append(float(np.hypot(a, b)))
        decls.append(float(np.arctan2(-b, a)))
    return float(np.median(ks)), float(np.median(decls))


def _load_raw_mag_lap_clean_init(lp, k_air, decl_rad):
    """Load lap with EKF2-free online raw-mag AHRS and raw-sensor ESKF initialization."""
    s = _compute_raw_mag_ahrs(lp, decl_rad=decl_rad, pitot_scale=k_air)
    # Keep traj.p[0], traj.v3[0], traj.q_bn[0] initialized from raw sensors ONLY
    # while saving PX4 EKF2 benign reference separately in s.ref_p_ned for offline scoring!
    s.ref_p_ned = s.traj.p.copy()
    s.traj.p = s.traj.p.copy()
    s.traj.v3 = s.traj.v3.copy()
    s.traj.q_bn = s.traj.q_bn.copy()
    s.traj.p[0] = s.traj.p0_raw
    s.traj.v3[0] = s.traj.v0_raw
    s.traj.q_bn[0] = s.traj.q0_raw
    return s


def _gen_raw_mag_train(lp, k_air, decl_rad):
    out = []
    sb = _load_raw_mag_lap_clean_init(lp, k_air, decl_rad)
    Fb = extract_features_3d(sb, cal_epochs=CAL_EPOCHS)
    Fb[:, 9] = 0.0
    for _ in range(5):
        out.append((Fb, sb.attack_mask_gnss.astype(int)))
    for i_vp, vp in enumerate([1.0, 2.0, 3.0]):
        for d_idx, t_on in enumerate([65.0, 95.0, 125.0]):
            s = _load_raw_mag_lap_clean_init(lp, k_air, decl_rad)
            t_off = min(t_on + 95.0, float(s.traj.t[-1]) - 15.0)
            s.inject_step_pulloff(t_attack=t_on, t_end=t_off, v_pull=vp,
                                  seed=i_vp * 100 + d_idx * 17)
            F = extract_features_3d(s, cal_epochs=CAL_EPOCHS)
            F[:, 9] = 0.0
            out.append((F, s.attack_mask_gnss.astype(int)))
    return out


def _eval_raw_mag_benign(lp, k_air, decl_rad, clf):
    s = _load_raw_mag_lap_clean_init(lp, k_air, decl_rad)
    F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True)
    F[:, 9] = 0.0
    ps = predict_probs_3d(clf, F, warmup_zero=CAL_EPOCHS)
    n_eval = len(ps) - CAL_EPOCHS
    fa_05 = int(np.sum(ps[CAL_EPOCHS:] >= 0.5))
    out = dict(
        lap=lp.name, yaw_rms_deg=s.raw_mag_yaw_rms_deg,
        n_eval=n_eval, fa_05=fa_05, fpr_05=fa_05 / max(n_eval, 1),
    )
    for m in ["none", "soft_vg_re"]:
        p_h, _, trc = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.2,
            reengage_win=8, reengage_std=3.0, record_trace=True,
        )
        err = np.linalg.norm(p_h[:, 0:2] - s.ref_p_ned[:, 0:2], axis=1)
        out[f"rmse_{m}"] = float(np.sqrt(np.mean(err[2000:] ** 2)))
        out[f"max_{m}"] = float(np.max(err[2000:]))
        if m == "soft_vg_re":
            out["adr_epochs"] = int(np.sum(trc["w_eff"][CAL_EPOCHS:] >= 0.5))
            out["vg_rej_epochs"] = int(np.sum(trc["vel_gated"][CAL_EPOCHS:]))
            # Count distinct latched episodes (rising edges of w_eff >= 0.5)
            w_bool = trc["w_eff"][CAL_EPOCHS:] >= 0.5
            edges = int(np.sum(np.diff(np.concatenate([[0], w_bool.astype(int)])) == 1))
            out["false_mit_episodes"] = edges
    return out


def _eval_raw_mag_trial(lp, k_air, decl_rad, clf, spec, ti):
    cond_name, atk_type, param = spec
    s = _load_raw_mag_lap_clean_init(lp, k_air, decl_rad)
    seed_val = 1000 + ti * 37
    if atk_type == "step":
        s.inject_step_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, v_pull=param, seed=seed_val)
    else:
        s.inject_ramp_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, a_pull=param, v_cap=2.0, seed=seed_val)
    F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True)
    F[:, 9] = 0.0
    ps = predict_probs_3d(clf, F, warmup_zero=CAL_EPOCHS)
    i_a, i_e = s.i_attack, s.i_end
    rows = []
    for m in ["none", "huber", "igg3", "mcckf", "cusum", "hard_vg", "soft_vg", "soft_vg_re", "oracle"]:
        p_h, _, _ = run_eskf_strategy(
            s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
            use_airdata_coasting=True, sigma_adr=1.2,
            reengage_win=8, reengage_std=3.0,
        )
        err = np.linalg.norm(p_h[:, 0:2] - s.ref_p_ned[:, 0:2], axis=1)
        rows.append(dict(
            lap=lp.name, condition=cond_name, trial=ti, method=m,
            benign_rmse=float(np.sqrt(np.mean(err[2000:i_a] ** 2))),
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            post_end_err=float(err[-1]),
        ))
    # Also add true Fixed-Point MCKF on raw mag AHRS
    p_fp, _ = run_custom_strategy(
        s, method="fp_mckf", sigma_mcc=3.0, use_adr=True, sigma_adr=1.2,
        init_from_gnss_ahrs=True, q0_override=s.traj.q0_raw,
    )
    err_fp = np.linalg.norm(p_fp[:, 0:2] - s.ref_p_ned[:, 0:2], axis=1)
    rows.append(dict(
        lap=lp.name, condition=cond_name, trial=ti, method="fp_mckf",
        benign_rmse=float(np.sqrt(np.mean(err_fp[2000:i_a] ** 2))),
        attack_rmse=float(np.sqrt(np.mean(err_fp[i_a:i_e] ** 2))),
        post_end_err=float(err_fp[-1]),
    ))
    return rows


def run_s1_raw_mag():
    print("\n=== [1/6] S1: EKF2-Free Online Raw-Magnetometer AHRS Heading Ablation ===", flush=True)
    t0 = time.time()
    k_raw, decl_raw = calibrate_gnss_free_train_params()
    print(f"  Train-calibrated (ZERO PX4 EKF2): k_air = {k_raw:.4f}, decl = {np.rad2deg(decl_raw):+.2f} deg", flush=True)

    nested_tr = Parallel(n_jobs=8)(delayed(_gen_raw_mag_train)(lp, k_raw, decl_raw) for lp in TRAIN_LAPS)
    clf = train_rf_detector([x for sub in nested_tr for x in sub],
                            warmup_drop=CAL_EPOCHS, flush_drop=20,
                            class_weight={0: 3.0, 1: 1.0})

    ben_rows = Parallel(n_jobs=8)(delayed(_eval_raw_mag_benign)(lp, k_raw, decl_raw, clf) for lp in TEST_LAPS)
    df_ben = pd.DataFrame(ben_rows)
    df_ben["k_air_cal"] = k_raw
    df_ben["decl_deg_cal"] = np.rad2deg(decl_raw)
    df_ben.to_csv(OUT / "exp7_real_raw_mag_benign.csv", index=False)
    print("  Raw-Mag Benign (8 unseen laps):")
    print(df_ben[["lap", "yaw_rms_deg", "fpr_05", "rmse_none", "rmse_soft_vg_re", "max_soft_vg_re", "false_mit_episodes"]].round(3).to_string(index=False))

    specs = [("step_0.5", "step", 0.5), ("step_1.0", "step", 1.0),
             ("step_2.0", "step", 2.0), ("step_3.0", "step", 3.0), ("ramp_0.05", "ramp", 0.05)]
    nested_ev = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_raw_mag_trial)(lp, k_raw, decl_raw, clf, sp, ti)
        for sp in specs for lp in TEST_LAPS for ti in range(3)
    )
    df_rm = pd.DataFrame([r for sub in nested_ev for r in sub])
    df_rm.to_csv(OUT / "exp7_real_raw_mag_ablation.csv", index=False)
    print(f"  Raw-Mag Attack Summary (finished in {time.time()-t0:.1f}s):")
    print(df_rm.groupby(["condition", "method"])[["attack_rmse", "post_end_err"]].mean().unstack("condition").round(2).to_string(), flush=True)
    return df_rm


# =============================================================================
# 2. S4: True Fixed-Point Iterative MCKF (Chen 2017) & Equal-FPR NIS/CUSUM
# =============================================================================
def _calibrate_sim_eqfpr_thresholds():
    """Calibrate 6-DOF chi-squared NIS gate & one-sided CUSUM threshold on benign
    training seeds (100..119) to match soft_vg_re's ~0.25% epoch benign FPR.
    """
    d2_all = []
    cusum_max_per_flight = []
    for seed in range(100, 120):
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
        s = Sensors3D(tr, seed=seed)
        r_p0, r_v0 = s.gnss_pos_sigma ** 2, s.gnss_vel_sigma ** 2
        eskf = ESKF3D(tr.p[0], tr.v3[0], tr.q_bn[0], imu_cfg=s.imu_cfg,
                      r_pos0=r_p0, r_vel0=r_v0, r_baro=s.baro_sigma**2,
                      r_yaw=max(s.head_sigma_rad, np.deg2rad(1.0))**2)
        g = b = h = 0
        c_stat, c_max = 0.0, 0.0
        for i in range(1, tr.n):
            eskf.predict(s.f_meas[i], s.omega_meas[i], s.dt)
            while b < len(s.baro_idx) and s.baro_idx[b] <= i:
                eskf.update_baro(s.baro_d[b]); b += 1
            while h < len(s.head_idx) and s.head_idx[h] <= i:
                eskf.update_yaw(s.head_meas[h]); h += 1
            if g < len(s.gnss_idx) and s.gnss_idx[g] <= i:
                zp, zv = s.gnss_p[g], s.gnss_v[g]
                nup, nuv = zp - eskf.p, zv - eskf.v
                Sp = eskf.P[0:3, 0:3] + np.diag([r_p0]*3)
                Sv = eskf.P[3:6, 3:6] + np.diag([r_v0]*3)
                d2 = float(nup @ np.linalg.solve(Sp, nup) + nuv @ np.linalg.solve(Sv, nuv))
                if g >= 45:
                    d2_all.append(d2)
                    c_stat = max(0.0, c_stat + (d2 - 12.0))
                    c_max = max(c_max, c_stat)
                eskf.update_gnss_pos(zp, [r_p0]*3)
                eskf.update_gnss_vel(zv, [r_v0]*3)
                g += 1
        cusum_max_per_flight.append(c_max)
    # 99.75th percentile -> ~0.25% target epoch FPR on training seeds
    nis_gate_eq = float(np.quantile(d2_all, 0.9975))
    # 90th percentile of flight-level CUSUM max -> ~10% flight-level FA rate (matching 3/30=10% flights in soft_vg_re!)
    cusum_h_eq = float(np.quantile(cusum_max_per_flight, 0.90))
    return nis_gate_eq, cusum_h_eq


def _eval_s4_sim_exp1(seed, vp, nis_gate, cusum_h):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
    i_a, i_e = s.i_attack, s.i_end
    rows = []
    configs = [
        ("fp_mckf_1.5", "fp_mckf", dict(sigma_mcc=1.5)),
        ("fp_mckf_3.0", "fp_mckf", dict(sigma_mcc=3.0)),
        ("fp_mckf_5.0", "fp_mckf", dict(sigma_mcc=5.0)),
        ("nis_chi2_eq_adr", "nis_chi2_eq", dict(nis_chi2_gate=nis_gate)),
        ("cusum_eq_adr", "cusum_eq_adr", dict(cusum_thresh=cusum_h)),
    ]
    for label, meth, kw in configs:
        p_h, _ = run_custom_strategy(s, method=meth, use_adr=True, sigma_adr=1.0, **kw)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, pull=vp, method=label,
            benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            post_err_360=float(err[-1]),
            recovered_5m=float(err[-1] < 5.0),
        ))
    return rows


def _eval_s4_sim_exp3(seed, ap, nis_gate, cusum_h):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed).inject_ramp_pulloff(T_ATTACK, T_END, a_pull=ap, v_cap=2.0)
    i_a, i_e = s.i_attack, s.i_end
    rows = []
    for label, meth, kw in [
        ("fp_mckf_3.0", "fp_mckf", dict(sigma_mcc=3.0)),
        ("nis_chi2_eq_adr", "nis_chi2_eq", dict(nis_chi2_gate=nis_gate)),
        ("cusum_eq_adr", "cusum_eq_adr", dict(cusum_thresh=cusum_h)),
    ]:
        p_h, _ = run_custom_strategy(s, method=meth, use_adr=True, sigma_adr=1.0, **kw)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        rows.append(dict(
            seed=seed, a_pull=ap, method=label,
            attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
            post_err_360=float(err[-1]),
        ))
    return rows


def _eval_s4_real_exp7(lp, k_air, spec, ti):
    cond_name, atk_type, param = spec
    s = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
    seed_val = 1000 + ti * 37
    if atk_type == "step":
        s.inject_step_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, v_pull=param, seed=seed_val)
    else:
        s.inject_ramp_pulloff(t_attack=REAL_T_ATK, t_end=REAL_T_END, a_pull=param, v_cap=2.0, seed=seed_val)
    p_h, _ = run_custom_strategy(s, method="fp_mckf", sigma_mcc=3.0, use_adr=True, sigma_adr=1.2)
    err = np.linalg.norm(p_h[:, 0:2] - s.traj.p[:, 0:2], axis=1)
    i_a, i_e = s.i_attack, s.i_end
    return dict(
        lap=lp.name, condition=cond_name, trial=ti, method="fp_mckf_3.0",
        benign_rmse=float(np.sqrt(np.mean(err[2000:i_a] ** 2))),
        attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
        post_end_err=float(err[-1]),
    )


def run_s4_baselines():
    print("\n=== [2/6] S4: True Fixed-Point Iterative MCKF (Chen 2017) & Equal-FPR NIS/CUSUM ===", flush=True)
    t0 = time.time()
    nis_gate, cusum_h = _calibrate_sim_eqfpr_thresholds()
    print(f"  Calibrated equal-FPR thresholds on train seeds 100..119: 6-DOF NIS gate={nis_gate:.2f} (chi2_6 99.75%=20.25), CUSUM h={cusum_h:.2f}", flush=True)

    # Verify benign FPR on test seeds 500..529
    ben_nis_rej, ben_cus_al, ben_tot = 0, 0, 0
    for seed in range(500, 530):
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
        s = Sensors3D(tr, seed=seed)
        _, info_n = run_custom_strategy(s, "nis_chi2_eq", nis_chi2_gate=nis_gate, use_adr=True, sigma_adr=1.0)
        _, info_c = run_custom_strategy(s, "cusum_eq_adr", cusum_thresh=cusum_h, use_adr=True, sigma_adr=1.0)
        ben_nis_rej += info_n["nis_rej_epochs"]
        ben_cus_al += int(info_c["cusum_alarm"])
        ben_tot += len(s.gnss_idx) - 45
    print(f"  Benign-only test verification (30 flights): NIS_eq rej={100*ben_nis_rej/ben_tot:.3f}%, CUSUM_eq latched flights={ben_cus_al}/30", flush=True)

    rows1 = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_s4_sim_exp1)(s, vp, nis_gate, cusum_h)
        for s in range(30) for vp in PULLS
    )
    df1 = pd.DataFrame([r for sub in rows1 for r in sub])
    df1["nis_gate_cal"] = nis_gate
    df1["cusum_h_cal"] = cusum_h
    df1.to_csv(OUT / "exp1_s4_fp_mckf_eqfpr.csv", index=False)

    rows3 = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_s4_sim_exp3)(s, ap, nis_gate, cusum_h)
        for s in range(20) for ap in [0.02, 0.05, 0.10]
    )
    df3 = pd.DataFrame([r for sub in rows3 for r in sub])
    df3.to_csv(OUT / "exp3_s4_fp_mckf_eqfpr.csv", index=False)

    # Real Pixhawk 6X FP-MCKF
    from run_real_pixhawk import calibrate_airframe_pitot_scale
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    specs = [("step_0.5", "step", 0.5), ("step_1.0", "step", 1.0),
             ("step_2.0", "step", 2.0), ("step_3.0", "step", 3.0), ("ramp_0.05", "ramp", 0.05)]
    rows7 = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_s4_real_exp7)(lp, k_air, sp, ti)
        for sp in specs for lp in TEST_LAPS for ti in range(3)
    )
    df7 = pd.DataFrame(rows7)
    df7.to_csv(OUT / "exp7_s4_fp_mckf.csv", index=False)

    print(f"  S4 completed in {time.time()-t0:.1f}s:")
    print("  Sim Exp1 S4 Summary:")
    print(df1.groupby(["method", "pull"])[["attack_rmse", "post_err_360", "recovered_5m"]].mean().unstack("pull").round(2).to_string())
    print("  Sim Exp3 S4 Summary:")
    print(df3.groupby(["method", "a_pull"])[["attack_rmse", "post_err_360"]].mean().unstack("a_pull").round(2).to_string())
    print("  Real Exp7 FP-MCKF Summary:")
    print(df7.groupby("condition")[["attack_rmse", "post_end_err"]].mean().round(2).to_string(), flush=True)


# =============================================================================
# 3. S7: Full 2nd-Order Taylor Phi + Sola (+0.5*[dtheta]_x) Reset Check
# =============================================================================
def _run_s7_seed(seed, clf_sim, use_adr):
    tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
    s = Sensors3D(tr, seed=seed, imu_grade="mems_consumer").inject_step_pulloff(T_ATTACK, T_END, 2.0)
    F, wh = extract_features_3d(s, return_wind=True)
    ps = predict_probs_3d(clf_sim, F, warmup_zero=45)
    i_a, i_e = s.i_attack, s.i_end

    # Run standard sparse eskf3d.py vs monkeypatched ESKF3DExact
    import eskf3d as mod_eskf
    rows = []
    for variant, cls in [("sparse_G_I", ESKF3D), ("exact_Phi2_SolaG", ESKF3DExact)]:
        orig_cls = mod_eskf.ESKF3D
        mod_eskf.ESKF3D = cls
        try:
            for m in ["none", "igg3", "soft_vg_re", "oracle"]:
                p_h, _, _ = run_eskf_strategy(
                    s, method=m, p_spoof_gnss=ps, w_hat_gnss=wh,
                    use_airdata_coasting=use_adr, sigma_adr=1.0,
                )
                err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
                rows.append(dict(
                    seed=seed, use_adr=use_adr, variant=variant, method=m,
                    benign_rmse=float(np.sqrt(np.mean(err[6000:i_a] ** 2))),
                    attack_rmse=float(np.sqrt(np.mean(err[i_a:i_e] ** 2))),
                    post_err_360=float(err[-1]),
                ))
        finally:
            mod_eskf.ESKF3D = orig_cls
    return rows


def run_s7_discretization_check(clf_sim):
    print("\n=== [3/6] S7: Full 2nd-Order Phi + Sola Reset Jacobian Regression Check ===", flush=True)
    t0 = time.time()
    r_adr = Parallel(n_jobs=N_JOBS)(delayed(_run_s7_seed)(s, clf_sim, True) for s in range(30))
    r_ins = Parallel(n_jobs=N_JOBS)(delayed(_run_s7_seed)(s, clf_sim, False) for s in range(20))
    df7s = pd.DataFrame([r for sub in (r_adr + r_ins) for r in sub])
    df7s.to_csv(OUT / "exp_s7_eskf_discretization.csv", index=False)

    piv = df7s.pivot(index=["use_adr", "method", "seed"], columns="variant", values=["attack_rmse", "post_err_360"])
    diff_atk = (piv["attack_rmse"]["exact_Phi2_SolaG"] - piv["attack_rmse"]["sparse_G_I"]).abs()
    diff_post = (piv["post_err_360"]["exact_Phi2_SolaG"] - piv["post_err_360"]["sparse_G_I"]).abs()
    summary = pd.DataFrame({
        "mean_sparse_atk": piv["attack_rmse"]["sparse_G_I"].groupby(["use_adr", "method"]).mean(),
        "mean_exact_atk": piv["attack_rmse"]["exact_Phi2_SolaG"].groupby(["use_adr", "method"]).mean(),
        "max_abs_diff_atk_m": diff_atk.groupby(["use_adr", "method"]).max(),
        "mean_sparse_post": piv["post_err_360"]["sparse_G_I"].groupby(["use_adr", "method"]).mean(),
        "mean_exact_post": piv["post_err_360"]["exact_Phi2_SolaG"].groupby(["use_adr", "method"]).mean(),
        "max_abs_diff_post_m": diff_post.groupby(["use_adr", "method"]).max(),
    }).round(4)
    print(f"  S7 finished in {time.time()-t0:.1f}s:")
    print(summary.to_string(), flush=True)


# =============================================================================
# 4. V2: Sync Exp 9A Real-Flight Classifiers to ALL 3 Pull Directions / Lap
# =============================================================================
def run_v2_sync_exp9a():
    print("\n=== [4/6] V2: Synchronizing Exp 9A Real-Flight Classifiers to 3 Dirs/Lap ===", flush=True)
    t0 = time.time()
    from run_real_pixhawk import calibrate_airframe_pitot_scale, _gen_real_train
    from run_mcckf_and_exp9 import _prepare_xy, _make_models

    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    r_tr_nested = Parallel(n_jobs=8)(delayed(_gen_real_train)(lp, k_air) for lp in TRAIN_LAPS)
    Xr_tr, yr_tr = _prepare_xy([x for sub in r_tr_nested for x in sub], warmup_drop=CAL_EPOCHS, flush_drop=20)

    # Pre-cache 8 benign laps + 24 step-2.0 trials + 24 step-3.0 trials (EXACT Exp 7 seeds!)
    ben_cache = []
    atk_cache = {2.0: [], 3.0: []}
    for lp in TEST_LAPS:
        sb = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
        Fb = extract_features_3d(sb, cal_epochs=CAL_EPOCHS); Fb[:, 9] = 0.0
        ben_cache.append((lp.name, Fb))
        for vp in (2.0, 3.0):
            for ti in range(3):
                sa = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
                sa.inject_step_pulloff(REAL_T_ATK, REAL_T_END, vp, seed=1000 + ti * 37)
                Fa, wha = extract_features_3d(sa, cal_epochs=CAL_EPOCHS, return_wind=True)
                Fa[:, 9] = 0.0
                atk_cache[vp].append((lp.name, ti, sa, Fa, wha))

    real_models = _make_models(real_weight=True)
    sw_real = np.where(yr_tr == 0, 3.0, 1.0)
    new_real_rows = []
    for name, mdl in real_models.items():
        if name == "HistGB":
            mdl.fit(Xr_tr, yr_tr, sample_weight=sw_real)
        elif name == "MLP_64_32":
            idx0 = np.flatnonzero(yr_tr == 0)
            idx1 = np.flatnonzero(yr_tr == 1)
            mdl.fit(Xr_tr[np.concatenate([idx0, idx0, idx0, idx1])],
                    yr_tr[np.concatenate([idx0, idx0, idx0, idx1])])
        else:
            mdl.fit(Xr_tr, yr_tr)
        if hasattr(mdl, "n_jobs"):
            mdl.set_params(n_jobs=1)
        t_s = time.perf_counter()
        for _ in range(200):
            mdl.predict_proba(Xr_tr[:1])
        inf_ms = (time.perf_counter() - t_s) * 1000.0 / 200.0

        y_true_all, y_score_all, fprs = [], [], []
        for _, Fb in ben_cache:
            ps_b = predict_probs_3d(mdl, Fb, warmup_zero=CAL_EPOCHS)
            fprs.append(float(np.mean(ps_b[CAL_EPOCHS:] >= 0.5)))
            y_true_all.append(np.zeros(len(ps_b) - CAL_EPOCHS))
            y_score_all.append(ps_b[CAL_EPOCHS:])

        rmse_by_vp = {2.0: [], 3.0: []}
        post_by_vp = {2.0: [], 3.0: []}
        for vp in (2.0, 3.0):
            for _, _, sa, Fa, wha in atk_cache[vp]:
                ps_a = predict_probs_3d(mdl, Fa, warmup_zero=CAL_EPOCHS)
                y_true_all.append(sa.attack_mask_gnss[sa.g_attack:sa.g_end].astype(int))
                y_score_all.append(ps_a[sa.g_attack:sa.g_end])
                p_h, _, _ = run_eskf_strategy(
                    sa, method="soft_vg_re", p_spoof_gnss=ps_a, w_hat_gnss=wha,
                    use_airdata_coasting=True, sigma_adr=1.2,
                    reengage_win=8, reengage_std=3.0,
                )
                err = np.linalg.norm(p_h[:, 0:2] - sa.traj.p[:, 0:2], axis=1)
                rmse_by_vp[vp].append(float(np.sqrt(np.mean(err[sa.i_attack:sa.i_end] ** 2))))
                post_by_vp[vp].append(float(err[-1]))

        auc = float(roc_auc_score(np.concatenate(y_true_all), np.concatenate(y_score_all)))
        new_real_rows.append(dict(
            domain="real_pixhawk", model=name, roc_auc=auc,
            benign_fpr_pct=float(np.mean(fprs) * 100.0),
            rmse_mid=float(np.mean(rmse_by_vp[2.0])),
            rmse_hi=float(np.mean(rmse_by_vp[3.0])),
            infer_ms=inf_ms,
        ))

    # Preserve existing sim_3d rows identically, replace real_pixhawk rows with 24-trial synchronized version
    df9a_old = pd.read_csv(OUT / "exp9a_classifiers.csv")
    df9a_sync = pd.concat([df9a_old[df9a_old.domain == "sim_3d"], pd.DataFrame(new_real_rows)], ignore_index=True)
    df9a_sync.to_csv(OUT / "exp9a_classifiers.csv", index=False)
    print(f"  Exp 9A synchronized in {time.time()-t0:.1f}s (RF_300_d12 should match Table 7: 79.10 / 52.76 m):")
    print(df9a_sync[df9a_sync.domain == "real_pixhawk"].round(3).to_string(index=False), flush=True)


# =============================================================================
# 5. S2: Flight-Level (8 Laps) & Session-Level (4 Pairs) Cluster Statistics
# =============================================================================
def _exact_sign_flip_p(diffs):
    """Exact two-sided paired sign-flip permutation p-value (2^N flips)."""
    diffs = np.asarray(diffs, dtype=float)
    obs = abs(float(np.mean(diffs)))
    n = len(diffs)
    cnt = 0
    total = 1 << n
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(diffs * np.array(bits)))) >= obs - 1e-12:
            cnt += 1
    return cnt / total


def _holm_bonferroni(pvals):
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _compute_cluster_table(df, source_tag):
    """Compute flight-level (N=8 laps) and session-level (N=4 lap pairs) paired stats."""
    conds = ["step_0.5", "step_1.0", "step_2.0", "step_3.0", "ramp_0.05"]
    # Map lap_050/051 -> S5, lap_060/061 -> S6, lap_070/071 -> S7, lap_080/081 -> S8
    df = df.copy()
    df["session"] = df["lap"].str[:6]  # 'lap_05', 'lap_06', 'lap_07', 'lap_08'
    rng = np.random.default_rng(2026)

    rows = []
    for ref_m in ["none", "igg3", "mcckf", "hard_vg", "oracle"]:
        if ref_m not in df["method"].unique():
            continue
        p_lap_list = []
        tmp_rows = []
        for cd in conds:
            sub = df[df.condition == cd]
            # 1) Flight-level mean per lap (N = 8, df = 7)
            lap_piv = sub.groupby(["lap", "method"])["attack_rmse"].mean().unstack("method")
            d_lap = (lap_piv["soft_vg_re"] - lap_piv[ref_m]).to_numpy()
            t_lap, p_lap = stats.ttest_rel(lap_piv["soft_vg_re"], lap_piv[ref_m])
            ci_lap = stats.t.interval(0.95, len(d_lap) - 1, loc=float(d_lap.mean()), scale=float(stats.sem(d_lap)))
            p_perm_lap = _exact_sign_flip_p(d_lap)
            # Flight-cluster bootstrap 95% CI (10,000 resamples of 8 laps)
            boot = np.array([rng.choice(d_lap, size=len(d_lap), replace=True).mean() for _ in range(10000)])
            b_lo, b_hi = np.quantile(boot, [0.025, 0.975])

            # 2) Session-pair mean (N = 4 pairs, df = 3)
            ses_piv = sub.groupby(["session", "method"])["attack_rmse"].mean().unstack("method")
            d_ses = (ses_piv["soft_vg_re"] - ses_piv[ref_m]).to_numpy()
            t_ses, p_ses = stats.ttest_rel(ses_piv["soft_vg_re"], ses_piv[ref_m])
            p_perm_ses = _exact_sign_flip_p(d_ses)

            p_lap_list.append(float(p_lap))
            tmp_rows.append(dict(
                heading_source=source_tag, condition=cd, baseline=ref_m,
                prop_mean=float(lap_piv["soft_vg_re"].mean()),
                ref_mean=float(lap_piv[ref_m].mean()),
                mean_diff_m=float(d_lap.mean()),
                ci95_lo_m=float(ci_lap[0]), ci95_hi_m=float(ci_lap[1]),
                boot95_lo_m=float(b_lo), boot95_hi_m=float(b_hi),
                lap_t_df7=float(t_lap), lap_p_ttest=float(p_lap),
                lap_p_perm256=float(p_perm_lap),
                ses_t_df3=float(t_ses), ses_p_ttest=float(p_ses),
                ses_p_perm16=float(p_perm_ses),
            ))
        adj = _holm_bonferroni(p_lap_list)
        for r, pa in zip(tmp_rows, adj):
            r["lap_p_holm5"] = float(pa)
            rows.append(r)
    return rows


def run_s2_cluster_stats(df_raw_mag):
    print("\n=== [5/6] S2: Flight-Level (N=8) & Session-Level (N=4) Cluster Statistics ===", flush=True)
    df_px4 = pd.read_csv(OUT / "exp7_real_pixhawk.csv")
    rows = _compute_cluster_table(df_px4, "px4_ekf2_heading") + _compute_cluster_table(df_raw_mag, "raw_mag_ahrs")
    df_st = pd.DataFrame(rows)
    df_st.to_csv(OUT / "exp7_flight_cluster_stats.csv", index=False)
    print("  Flight-level & Session-level paired stats (proposed vs none):")
    sub = df_st[df_st.baseline == "none"][[
        "heading_source", "condition", "mean_diff_m", "ci95_lo_m", "ci95_hi_m",
        "lap_p_ttest", "lap_p_holm5", "lap_p_perm256", "ses_p_ttest",
    ]]
    print(sub.to_string(index=False), flush=True)
    print("\n  Flight-level paired stats (proposed vs known-mask ADR ref 'oracle'):")
    sub_o = df_st[df_st.baseline == "oracle"][[
        "heading_source", "condition", "mean_diff_m", "lap_p_ttest", "lap_p_perm256",
    ]]
    print(sub_o.to_string(index=False), flush=True)


# =============================================================================
# 6. S5 & S8: Layer-1 Blocking Rate, Benign Mitigation Audit, Hardware Runtime
# =============================================================================
def run_s5_s8_audits(clf_sim):
    print("\n=== [6/6] S5 & S8: Layer-1 Blocking Audit, Benign Episodes, & Full Runtime/Memory ===", flush=True)
    # --- S5: Layer-1 epoch-1 velocity-gate blocking probability under noise ---
    l1_rows = []
    # Simulation (30 seeds x 4 pull rates)
    for vp in PULLS:
        blk_e1, blk_any3 = [], []
        for seed in range(30):
            tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
            s = Sensors3D(tr, seed=seed).inject_step_pulloff(T_ATTACK, T_END, vp)
            F, wh = extract_features_3d(s, return_wind=True)
            ps = predict_probs_3d(clf_sim, F, warmup_zero=45)
            _, _, trc = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                          use_airdata_coasting=True, sigma_adr=1.0, record_trace=True)
            ga = s.g_attack
            blk_e1.append(bool(trc["vel_gated"][ga]))
            blk_any3.append(bool(np.any(trc["vel_gated"][ga:ga + 3])))
        l1_rows.append(dict(
            domain="sim_3d", tau_v_ms=0.40, pull_ms=vp, n_trials=30,
            epoch1_block_pct=100.0 * float(np.mean(blk_e1)),
            first3_block_pct=100.0 * float(np.mean(blk_any3)),
        ))

    # Real Pixhawk 6X (24 trials x 4 step rates)
    from run_real_pixhawk import calibrate_airframe_pitot_scale, _gen_real_train
    k_air = calibrate_airframe_pitot_scale(TRAIN_LAPS)
    nested_tr = Parallel(n_jobs=8)(delayed(_gen_real_train)(lp, k_air) for lp in TRAIN_LAPS)
    clf_real = train_rf_detector([x for sub in nested_tr for x in sub],
                                 warmup_drop=CAL_EPOCHS, flush_drop=20,
                                 class_weight={0: 3.0, 1: 1.0})
    for vp in [0.5, 1.0, 2.0, 3.0]:
        blk_e1, blk_any3 = [], []
        for lp in TEST_LAPS:
            for ti in range(3):
                s = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
                s.inject_step_pulloff(REAL_T_ATK, REAL_T_END, vp, seed=1000 + ti * 37)
                F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True); F[:, 9] = 0.0
                ps = predict_probs_3d(clf_real, F, warmup_zero=CAL_EPOCHS)
                _, _, trc = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                              use_airdata_coasting=True, sigma_adr=1.2,
                                              reengage_win=8, reengage_std=3.0, record_trace=True)
                ga = s.g_attack
                blk_e1.append(bool(trc["vel_gated"][ga]))
                blk_any3.append(bool(np.any(trc["vel_gated"][ga:ga + 3])))
        l1_rows.append(dict(
            domain="real_pixhawk", tau_v_ms=1.00, pull_ms=vp, n_trials=24,
            epoch1_block_pct=100.0 * float(np.mean(blk_e1)),
            first3_block_pct=100.0 * float(np.mean(blk_any3)),
        ))
    df_l1 = pd.DataFrame(l1_rows)
    df_l1.to_csv(OUT / "exp_s5_layer1_blocking.csv", index=False)
    print("  S5 Layer-1 Epoch-1 Blocking Probability Under Noise:")
    print(df_l1.round(1).to_string(index=False))

    # --- S8: Flight-level benign false-mitigation / velocity-rej / ADR takeover audit ---
    ben_audit = []
    for seed in range(500, 530):
        tr = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=seed, wind_speed=2.0, wind_gust_std=0.35)
        s = Sensors3D(tr, seed=seed)
        F, wh = extract_features_3d(s, return_wind=True)
        ps = predict_probs_3d(clf_sim, F, warmup_zero=45)
        p_h, _, trc = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                        use_airdata_coasting=True, sigma_adr=1.0, record_trace=True)
        err = np.linalg.norm(p_h[:, 0:2] - tr.p[:, 0:2], axis=1)
        w_bool = trc["w_eff"][45:] >= 0.5
        episodes = int(np.sum(np.diff(np.concatenate([[0], w_bool.astype(int)])) == 1))
        ben_audit.append(dict(
            domain="sim_3d", flight=f"seed_{seed}", n_eval=len(w_bool),
            det_fa_epochs=int(np.sum(ps[45:] >= 0.5)),
            vg_rej_epochs=int(np.sum(trc["vel_gated"][45:])),
            adr_epochs=int(np.sum(w_bool)),
            false_mit_episodes=episodes,
            benign_rmse=float(np.sqrt(np.mean(err[6000:] ** 2))),
            benign_max_err=float(np.max(err[6000:])),
        ))
    for lp in TEST_LAPS:
        s = load_idf_lap(lp, cal_sec=CAL_EPOCHS, fixed_pitot_scale=k_air)
        F, wh = extract_features_3d(s, cal_epochs=CAL_EPOCHS, return_wind=True); F[:, 9] = 0.0
        ps = predict_probs_3d(clf_real, F, warmup_zero=CAL_EPOCHS)
        p_h, _, trc = run_eskf_strategy(s, method="soft_vg_re", p_spoof_gnss=ps, w_hat_gnss=wh,
                                        use_airdata_coasting=True, sigma_adr=1.2,
                                        reengage_win=8, reengage_std=3.0, record_trace=True)
        err = np.linalg.norm(p_h[:, 0:2] - s.traj.p[:, 0:2], axis=1)
        w_bool = trc["w_eff"][CAL_EPOCHS:] >= 0.5
        episodes = int(np.sum(np.diff(np.concatenate([[0], w_bool.astype(int)])) == 1))
        ben_audit.append(dict(
            domain="real_pixhawk_px4head", flight=lp.name, n_eval=len(w_bool),
            det_fa_epochs=int(np.sum(ps[CAL_EPOCHS:] >= 0.5)),
            vg_rej_epochs=int(np.sum(trc["vel_gated"][CAL_EPOCHS:])),
            adr_epochs=int(np.sum(w_bool)),
            false_mit_episodes=episodes,
            benign_rmse=float(np.sqrt(np.mean(err[2000:] ** 2))),
            benign_max_err=float(np.max(err[2000:])),
        ))
    df_ba = pd.DataFrame(ben_audit)
    df_ba.to_csv(OUT / "exp_s8_benign_mitigation_audit.csv", index=False)
    print("\n  S8 Benign Flight-Level Mitigation Audit Summary:")
    for dom, g in df_ba.groupby("domain"):
        print(f"    {dom}: flights={len(g)} | det_FPR={100*g.det_fa_epochs.sum()/g.n_eval.sum():.3f}% | "
              f"VG_rej={100*g.vg_rej_epochs.sum()/g.n_eval.sum():.2f}% | "
              f"ADR_takeover={100*g.adr_epochs.sum()/g.n_eval.sum():.2f}% ({int(g.adr_epochs.sum())} s across {(g.false_mit_episodes>0).sum()}/{len(g)} flights, {int(g.false_mit_episodes.sum())} episodes) | "
              f"mean_RMSE={g.benign_rmse.mean():.2f} m | max_err={g.benign_max_err.max():.2f} m")

    # --- S8: Full End-to-End Runtime, Tail Latency & Peak Memory with Hardware Metadata ---
    tr0 = Trajectory3D(dt=DT, t_total=T_TOTAL, seed=0, wind_speed=2.0, wind_gust_std=0.35)
    s0 = Sensors3D(tr0, seed=0)
    clf_sim.set_params(n_jobs=1)
    F0 = extract_features_3d(s0)
    # Train compact RF_50_d8 on same dataset for single-core comparison
    from run_sim_benchmarks import _gen_train_seed
    from run_mcckf_and_exp9 import _prepare_xy
    tr_nested = Parallel(n_jobs=N_JOBS)(delayed(_gen_train_seed)(seed) for seed in range(100, 120))
    X_tr, y_tr = _prepare_xy([x for sub in tr_nested for x in sub], warmup_drop=45, flush_drop=20)
    clf_50 = RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=1)
    clf_50.fit(X_tr, y_tr)

    eskf_p = ESKF3D(tr0.p[0], tr0.v3[0], tr0.q_bn[0], imu_cfg=s0.imu_cfg)
    # Time 100 Hz predict (2000 calls), 1 Hz GNSS update (300 calls), 1 Hz feature window update (300 calls), RF-300 & RF-50 (300 calls)
    t_pred = []
    for i in range(1, 2001):
        t_a = time.perf_counter()
        eskf_p.predict(s0.f_meas[i], s0.omega_meas[i], DT)
        t_pred.append((time.perf_counter() - t_a) * 1000.0)
    t_upd = []
    for g in range(300):
        t_a = time.perf_counter()
        eskf_p.update_gnss_pos(s0.gnss_p[g], [6.25]*3)
        eskf_p.update_gnss_vel(s0.gnss_v[g], [0.01]*3)
        t_upd.append((time.perf_counter() - t_a) * 1000.0)
    t_rf300 = []
    for g in range(300):
        x1 = F0[g:g+1]
        t_a = time.perf_counter()
        clf_sim.predict_proba(x1)
        t_rf300.append((time.perf_counter() - t_a) * 1000.0)
    t_rf50 = []
    for g in range(300):
        x1 = F0[g:g+1]
        t_a = time.perf_counter()
        clf_50.predict_proba(x1)
        t_rf50.append((time.perf_counter() - t_a) * 1000.0)
    # Feature extraction (rolling W=20 slice + wind update) amortized per epoch
    t_feat_start = time.perf_counter()
    for _ in range(3):
        # Measure pure feature-window computation (excluding shadow ESKF already counted as 2nd ESKF)
        nu_p_d = np.random.randn(360, 3); nu_v_d = np.random.randn(360, 3)
        r_kin_d = np.random.randn(360, 2)
        for k in range(360):
            w = slice(max(0, k - 19), k + 1)
            _ = (float(np.mean(np.linalg.norm(nu_p_d[w], axis=1))),
                 float(np.linalg.norm(np.mean(r_kin_d[w], axis=0))),
                 float(np.linalg.norm(np.mean(nu_v_d[w, :2], axis=0))))
    t_feat_ms = (time.perf_counter() - t_feat_start) * 1000.0 / (3 * 360)

    # Peak Python memory allocation for a full 360 s flight + RF inference
    tracemalloc.start()
    F_m, wh_m = extract_features_3d(s0, return_wind=True)
    ps_m = predict_probs_3d(clf_sim, F_m, warmup_zero=45)
    run_eskf_strategy(s0, method="soft_vg_re", p_spoof_gnss=ps_m, w_hat_gnss=wh_m, use_airdata_coasting=True, sigma_adr=1.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cpu_name = platform.processor()
    try:
        import subprocess
        out_cpu = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True, timeout=5
        ).strip()
        if out_cpu:
            cpu_name = out_cpu
    except Exception:
        pass

    rt_rows = [
        dict(component="ESKF_predict_100Hz_single", rate_hz=100, mean_ms=np.mean(t_pred), p95_ms=np.percentile(t_pred, 95), max_ms=np.max(t_pred), ms_per_flight_s=100*np.mean(t_pred)),
        dict(component="ESKF_GNSS_update_1Hz_single", rate_hz=1, mean_ms=np.mean(t_upd), p95_ms=np.percentile(t_upd, 95), max_ms=np.max(t_upd), ms_per_flight_s=np.mean(t_upd)),
        dict(component="Feature_window_and_wind_1Hz", rate_hz=1, mean_ms=t_feat_ms, p95_ms=t_feat_ms, max_ms=t_feat_ms, ms_per_flight_s=t_feat_ms),
        dict(component="RF_300_d12_1Hz_1core", rate_hz=1, mean_ms=np.mean(t_rf300), p95_ms=np.percentile(t_rf300, 95), max_ms=np.max(t_rf300), ms_per_flight_s=np.mean(t_rf300)),
        dict(component="RF_50_d8_1Hz_1core", rate_hz=1, mean_ms=np.mean(t_rf50), p95_ms=np.percentile(t_rf50, 95), max_ms=np.max(t_rf50), ms_per_flight_s=np.mean(t_rf50)),
    ]
    total_300 = 2 * (100 * np.mean(t_pred) + np.mean(t_upd)) + t_feat_ms + np.mean(t_rf300)
    total_50 = 2 * (100 * np.mean(t_pred) + np.mean(t_upd)) + t_feat_ms + np.mean(t_rf50)
    rt_rows.append(dict(component="Total_dual_ESKF_plus_RF300", rate_hz=1, mean_ms=total_300, p95_ms=np.nan, max_ms=np.nan, ms_per_flight_s=total_300))
    rt_rows.append(dict(component="Total_dual_ESKF_plus_RF50", rate_hz=1, mean_ms=total_50, p95_ms=np.nan, max_ms=np.nan, ms_per_flight_s=total_50))
    df_rt = pd.DataFrame(rt_rows)
    df_rt["cpu"] = cpu_name
    df_rt["os"] = f"{platform.system()} {platform.release()}"
    df_rt["python"] = platform.python_version()
    df_rt["numpy"] = np.__version__
    df_rt["scipy"] = scipy.__version__
    df_rt["sklearn"] = sklearn.__version__
    df_rt["peak_py_mem_mb"] = peak_bytes / (1024.0 * 1024.0)
    df_rt.to_csv(OUT / "exp8_runtime_detailed.csv", index=False)
    print("\n  S8 Detailed Desktop Runtime & Environment:")
    print(f"    CPU={cpu_name} | OS={platform.system()} {platform.release()} | Py={platform.python_version()} | "
          f"NumPy={np.__version__} | SciPy={scipy.__version__} | sklearn={sklearn.__version__} | Peak Py RAM={peak_bytes/(1024*1024):.2f} MB")
    print(df_rt[["component", "mean_ms", "p95_ms", "max_ms", "ms_per_flight_s"]].round(4).to_string(index=False), flush=True)


def main():
    T0 = time.time()
    print(f"Using IDF_DS Pixhawk logs from: {IDF_BASE} (exists={IDF_BASE.exists()})", flush=True)
    df_rm = run_s1_raw_mag()
    run_s4_baselines()
    clf_sim = build_detector()
    run_s7_discretization_check(clf_sim)
    run_s2_cluster_stats(df_rm)
    run_s5_s8_audits(clf_sim)
    print(f"\nALL SUBSTANTIVE REVISION ABLATIONS & AUDITS COMPLETE in {time.time()-T0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
