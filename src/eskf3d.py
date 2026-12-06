# -*- coding: utf-8 -*-
"""15-State 3D Quaternion Error-State Kalman Filter (ESKF) for INS/GNSS fusion
with optional Pitot air-data velocity aiding (Air-Data Dead Reckoning) and
10 mitigation & robust-filtering strategies.

Nominal state (16 scalars):
  p   [0:3]  : NED position [m]
  v   [3:6]  : NED velocity [m/s]
  q   [6:10] : unit quaternion q_bn (body FRD -> NED, scalar-first [w,x,y,z])
  ba  [10:13]: body accelerometer bias [m/s^2]
  bg  [13:16]: body gyroscope bias [rad/s]

Error state (15 scalars):
  dx = [dp(3), dv(3), dtheta_n(3), dba(3), dbg(3)]
  using left-multiplicative NED attitude error: R_true = exp([dtheta_n]_x) R_hat.

All measurement updates use the numerically stable Joseph covariance form.
"""
import numpy as np
from trajectory3d import G_NED, quat_to_rotmat, quat_to_euler, quat_mul, rotvec_to_quat


def wrap_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class ESKF3D:
    """Fast 15-state 3D Quaternion ESKF (NED) with Joseph-form updates."""

    def __init__(self, p0, v0, q0, imu_cfg=None,
                 r_pos0=6.25, r_vel0=0.01, r_baro=1.44,
                 r_yaw=(np.deg2rad(1.5) ** 2), r_adr=1.44):
        self.p = np.array(p0, dtype=float).copy()
        self.v = np.array(v0, dtype=float).copy()
        self.q = np.array(q0, dtype=float).copy()
        self.q /= np.linalg.norm(self.q)
        self.ba = np.zeros(3, dtype=float)
        self.bg = np.zeros(3, dtype=float)

        if imu_cfg is None:
            imu_cfg = dict(
                accel_bias0=0.05, accel_bias_gm=0.015, accel_tau=300.0, accel_noise=0.05,
                gyro_bias0_deg=0.08, gyro_bias_gm_deg=0.015, gyro_tau=300.0, gyro_noise_deg=0.10,
            )
        self.tau_a = float(imu_cfg["accel_tau"])
        self.tau_g = float(imu_cfg["gyro_tau"])
        self.sigma_a = float(imu_cfg["accel_noise"])
        self.sigma_g = float(np.deg2rad(imu_cfg["gyro_noise_deg"]))
        self.sigma_ba_gm = float(imu_cfg["accel_bias_gm"])
        self.sigma_bg_gm = float(np.deg2rad(imu_cfg["gyro_bias_gm_deg"]))

        self.q_ba_c = 2.0 * (self.sigma_ba_gm ** 2) / self.tau_a
        self.q_bg_c = 2.0 * (self.sigma_bg_gm ** 2) / self.tau_g

        self.P = np.diag([
            9.0, 9.0, 9.0,
            0.25, 0.25, 0.25,
            np.deg2rad(1.5)**2, np.deg2rad(1.5)**2, np.deg2rad(3.0)**2,
            imu_cfg["accel_bias0"]**2, imu_cfg["accel_bias0"]**2, imu_cfg["accel_bias0"]**2,
            np.deg2rad(imu_cfg["gyro_bias0_deg"])**2,
            np.deg2rad(imu_cfg["gyro_bias0_deg"])**2,
            np.deg2rad(imu_cfg["gyro_bias0_deg"])**2,
        ])

        self.r_pos0 = float(r_pos0)
        self.r_vel0 = float(r_vel0)
        self.r_baro = float(r_baro)
        self.r_yaw = float(r_yaw)
        self.r_adr = float(r_adr)
        self.I15 = np.eye(15)
        self.nis_hist = []

        # Pre-allocated buffers for fast predict()
        self._F = np.eye(15)
        self._Q = np.zeros((15, 15))
        self._Hp = np.zeros((3, 15))
        self._Hp[0:3, 0:3] = np.eye(3)
        self._Hv = np.zeros((3, 15))
        self._Hv[0:3, 3:6] = np.eye(3)
        self._Hadr = np.zeros((2, 15))
        self._Hadr[0:2, 3:5] = np.eye(2)
        self._Hb = np.zeros((1, 15))
        self._Hb[0, 2] = 1.0
        self._Hy = np.zeros((1, 15))
        self._Hy[0, 8] = 1.0

    def predict(self, f_meas, omega_meas, dt):
        """Strapdown IMU mechanization + 15-state error covariance propagation."""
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

        F = self._F
        F[0, 3] = dt; F[1, 4] = dt; F[2, 5] = dt
        # -skew(f_n) = [[0, fz, -fy], [-fz, 0, fx], [fy, -fx, 0]]
        fx, fy, fz = f_n[0], f_n[1], f_n[2]
        hdt2 = 0.5 * dt * dt
        F[3, 6] = 0.0;      F[3, 7] = fz * dt;  F[3, 8] = -fy * dt
        F[4, 6] = -fz * dt; F[4, 7] = 0.0;      F[4, 8] = fx * dt
        F[5, 6] = fy * dt;  F[5, 7] = -fx * dt; F[5, 8] = 0.0

        F[0, 6] = 0.0;        F[0, 7] = fz * hdt2;  F[0, 8] = -fy * hdt2
        F[1, 6] = -fz * hdt2; F[1, 7] = 0.0;        F[1, 8] = fx * hdt2
        F[2, 6] = fy * hdt2;  F[2, 7] = -fx * hdt2; F[2, 8] = 0.0

        F[3:6, 9:12] = -R_bn * dt
        F[0:3, 9:12] = -R_bn * hdt2
        F[6:9, 12:15] = -R_bn * dt
        F[9, 9] = phi_a;   F[10, 10] = phi_a; F[11, 11] = phi_a
        F[12, 12] = phi_g; F[13, 13] = phi_g; F[14, 14] = phi_g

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

        P = F @ self.P @ F.T + Q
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
        self.P = 0.5 * (P + P.T)
        return K, S

    def update_baro(self, z_d):
        innov = np.array([z_d - self.p[2]])
        self._inject_and_joseph(self._Hb, innov, np.array([[self.r_baro]]))
        return float(innov[0])

    def update_yaw(self, z_psi):
        _, theta, psi_hat = quat_to_euler(self.q)
        innov = np.array([wrap_pi(z_psi - psi_hat)])
        t_th = np.tan(np.clip(theta, -1.2, 1.2))
        # Left-multiplicative NED attitude error R_true = Exp(dtheta) * R_hat:
        # r1 = [cos(th)*cos(psi), cos(th)*sin(psi), -sin(th)]^T, dr1 = dtheta x r1
        # => dpsi = +cos(psi)*tan(th)*dth_N + sin(psi)*tan(th)*dth_E + dth_D
        self._Hy[0, 6] = np.cos(psi_hat) * t_th
        self._Hy[0, 7] = np.sin(psi_hat) * t_th
        self._inject_and_joseph(self._Hy, innov, np.array([[self.r_yaw]]))
        return float(innov[0])

    def update_airdata_vel(self, z_v_horiz, r_adr=None):
        """Air-data horizontal velocity aiding: z_v = v_air * e_psi + w_hat.

        Stabilizes horizontal velocity and tilt (pitch/roll) during GNSS-denied
        coasting, preventing cubic MEMS gyro-bias tilt divergence!
        """
        r = self.r_adr if r_adr is None else r_adr
        innov = z_v_horiz - self.v[0:2]
        self._inject_and_joseph(self._Hadr, innov, np.diag([r, r]))
        return innov

    def update_gnss_pos(self, z_p, R_vec):
        innov = z_p - self.p
        K, S = self._inject_and_joseph(self._Hp, innov, np.diag(R_vec))
        return innov, K, S

    def update_gnss_vel(self, z_v, R_vec):
        innov = z_v - self.v
        K, S = self._inject_and_joseph(self._Hv, innov, np.diag(R_vec))
        return innov, K, S

    def update_gnss_robust(self, z_p, z_v, mode="huber", r_pos0=None, r_vel0=None):
        rp0 = self.r_pos0 if r_pos0 is None else r_pos0
        rv0 = self.r_vel0 if r_vel0 is None else r_vel0

        nu_p = z_p - self.p
        Sp0 = self.P[0:3, 0:3] + np.diag([rp0] * 3)
        up = np.abs(nu_p) / np.sqrt(np.maximum(np.diag(Sp0), 1e-12))
        wp = _robust_weights(up, mode=mode)
        Rp = np.full(3, rp0) / np.maximum(wp, 1e-8)
        self._inject_and_joseph(self._Hp, nu_p, np.diag(Rp))

        nu_v = z_v - self.v
        Sv0 = self.P[3:6, 3:6] + np.diag([rv0] * 3)
        uv = np.abs(nu_v) / np.sqrt(np.maximum(np.diag(Sv0), 1e-12))
        wv = _robust_weights(uv, mode=mode)
        Rv = np.full(3, rv0) / np.maximum(wv, 1e-8)
        self._inject_and_joseph(self._Hv, nu_v, np.diag(Rv))
        return nu_p, nu_v

    def update_gnss_nis(self, z_p, z_v, gate=3.0, r_cap=1e6, window=10):
        nu_p = z_p - self.p
        Rp = np.full(3, self.r_pos0)
        Sp = self.P[0:3, 0:3] + np.diag(Rp)
        stat = float(nu_p @ np.linalg.solve(Sp, nu_p))
        self.nis_hist.append(stat)
        if len(self.nis_hist) > window:
            self.nis_hist.pop(0)
        nis = float(np.mean(self.nis_hist))
        scale = 1.0
        if nis > gate:
            scale = min(nis / gate, r_cap / self.r_pos0)
            Rp = Rp * scale
        self._inject_and_joseph(self._Hp, nu_p, np.diag(Rp))

        nu_v = z_v - self.v
        Rv = np.full(3, self.r_vel0) * scale
        self._inject_and_joseph(self._Hv, nu_v, np.diag(Rv))
        return nu_p, nu_v


def _robust_weights(u, mode="huber"):
    u = np.asarray(u, dtype=float)
    if mode == "huber":
        c = 1.345
        return np.where(u <= c, 1.0, c / np.maximum(u, 1e-12))
    elif mode == "igg3":
        k0, k1 = 2.0, 4.5
        w = np.ones_like(u)
        mid = (u > k0) & (u <= k1)
        w[mid] = (k0 / u[mid]) * (((k1 - u[mid]) / (k1 - k0)) ** 2)
        w[u > k1] = 1e-8
        return w
    elif mode == "mcckf":
        # Maximum Correntropy Criterion KF with Gaussian kernel (bandwidth sigma=3.0)
        sigma_mcc = 3.0
        return np.maximum(np.exp(-0.5 * (u / sigma_mcc) ** 2), 1e-8)
    raise ValueError(f"Unknown robust mode: {mode}")


def soft_weight(p, p_lo=0.3, p_hi=0.9, lam=1e6):
    w = np.clip((p - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    return 1.0 + lam * w * w


def run_eskf_strategy(sensors, method="soft_vg_re", p_spoof_gnss=None,
                      w_hat_gnss=None,
                      p_lo=0.3, p_hi=0.9, lam_p=1e6, lam_v=1e8,
                      vel_gate_k=4.0, reengage_win=10, reengage_std=2.5,
                      reengage_slope=0.35,
                      use_airdata_coasting=True, sigma_adr=1.2,
                      record_trace=False):
    """Run the 15-state 3D ESKF with any of the 10 mitigation strategies.

    If `use_airdata_coasting=True` and `w_hat_gnss` is provided (or estimated
    causally online), Pitot airspeed + magnetometer + suspicion-frozen ambient
    wind provides secondary horizontal velocity aiding (Air-Data Dead Reckoning)
    ONLY when GNSS is rejected/heavily downweighted (so during benign flight all
    methods share the exact same GNSS/INS/baro/mag baseline, while during GNSS
    rejection ADR stabilizes 3D MEMS tilt without using spoofed GNSS!).
    """
    traj = sensors.traj
    n = traj.n
    dt = sensors.dt

    r_pos0 = sensors.gnss_pos_sigma ** 2
    r_vel0 = sensors.gnss_vel_sigma ** 2
    r_baro = sensors.baro_sigma ** 2
    r_yaw = (max(sensors.head_sigma_rad, np.deg2rad(1.0))) ** 2
    r_adr = sigma_adr ** 2

    eskf = ESKF3D(
        traj.p[0], traj.v3[0], traj.q_bn[0],
        imu_cfg=sensors.imu_cfg,
        r_pos0=r_pos0, r_vel0=r_vel0, r_baro=r_baro, r_yaw=r_yaw, r_adr=r_adr,
    )

    p_hist = np.zeros((n, 3), dtype=float)
    v_hist = np.zeros((n, 3), dtype=float)
    p_hist[0] = eskf.p
    v_hist[0] = eskf.v

    # Pre-interpolate airspeed & heading onto GNSS epochs for ADR velocity aiding
    head_g = np.interp(sensors.gnss_idx, sensors.head_idx, np.unwrap(sensors.head_meas))
    asp_g = np.interp(sensors.gnss_idx, sensors.airspeed_idx, sensors.airspeed)

    # Causal fallback wind estimate if not passed in
    if w_hat_gnss is None:
        w_cur = np.zeros(2, dtype=float)
        w_hat_gnss = np.zeros((len(sensors.gnss_idx), 2), dtype=float)
        for k in range(len(sensors.gnss_idx)):
            v_air_v = asp_g[k] * np.array([np.cos(head_g[k]), np.sin(head_g[k])])
            w_raw = sensors.gnss_v_spoofed[k, 0:2] - v_air_v
            if k < 45:
                w_cur = (k * w_cur + w_raw) / (k + 1.0)
            w_hat_gnss[k] = w_cur

    trace = None
    if record_trace:
        K_g = len(sensors.gnss_idx)
        trace = dict(
            t=traj.t[sensors.gnss_idx].copy(),
            p_err=np.zeros(K_g),
            v_err=np.zeros(K_g),
            ba_err=np.zeros(K_g),
            tilt_err_deg=np.zeros(K_g),
            nu_v_norm=np.zeros(K_g),
            nu_p_norm=np.zeros(K_g),
            p_spoof=np.zeros(K_g),
            w_eff=np.zeros(K_g),
            vel_gated=np.zeros(K_g, dtype=bool),
            reacq_event=np.zeros(K_g, dtype=bool),
            kv_norm=np.zeros(K_g),
            kba_norm=np.zeros(K_g),
            kth_norm=np.zeros(K_g),
        )

    g = 0
    b = 0
    h = 0
    n_g = len(sensors.gnss_idx)
    n_b = len(sensors.baro_idx)
    n_h = len(sensors.head_idx)

    cusum_stat = 0.0
    cusum_alarm = False
    in_mitigation = False
    consec_alarm = 0
    reacq_nu_hist = []
    reacq_clear_cnt = 0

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
            ps = float(p_spoof_gnss[g]) if p_spoof_gnss is not None else 0.0

            nu_p_pre = z_p - eskf.p
            nu_v_pre = z_v - eskf.v
            nu_v_norm = float(np.linalg.norm(nu_v_pre))
            nu_p_norm = float(np.linalg.norm(nu_p_pre))

            # Dynamics-consistency velocity gate: ||nu_v|| <= k * sigma_v
            vg_thresh = vel_gate_k * sensors.gnss_vel_sigma
            vel_step_ok = (nu_v_norm <= vg_thresh)

            # Air-data pseudo-velocity (immune to GNSS spoofing!)
            z_v_adr = asp_g[g] * np.array([np.cos(head_g[g]), np.sin(head_g[g])]) + w_hat_gnss[g]

            reacq_fired = False
            kv_n = 0.0
            kba_n = 0.0
            kth_n = 0.0
            w_eff = 0.0
            is_coasting = False

            if method == "none":
                eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                _, Kv, _ = eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))

            elif method == "nis":
                eskf.update_gnss_nis(z_p, z_v, gate=3.0, r_cap=1e6, window=10)

            elif method == "huber":
                eskf.update_gnss_robust(z_p, z_v, mode="huber", r_pos0=r_pos0, r_vel0=r_vel0)

            elif method == "igg3":
                eskf.update_gnss_robust(z_p, z_v, mode="igg3", r_pos0=r_pos0, r_vel0=r_vel0)

            elif method == "mcckf":
                eskf.update_gnss_robust(z_p, z_v, mode="mcckf", r_pos0=r_pos0, r_vel0=r_vel0)

            elif method == "cusum":
                Sp = eskf.P[0:3, 0:3] + np.diag([r_pos0] * 3)
                Sv = eskf.P[3:6, 3:6] + np.diag([r_vel0] * 3)
                d2 = float(nu_p_pre @ np.linalg.solve(Sp, nu_p_pre)
                           + nu_v_pre @ np.linalg.solve(Sv, nu_v_pre))
                cusum_stat = max(0.0, cusum_stat + (d2 - 12.0))
                if cusum_stat > 35.0:
                    cusum_alarm = True
                if not cusum_alarm:
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    _, Kv, _ = eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                    kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                    kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                    kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))
                else:
                    w_eff = 1.0
                    is_coasting = True

            elif method == "oracle":
                if not sensors.attack_mask_gnss[g]:
                    if g > 0 and sensors.attack_mask_gnss[g - 1]:
                        eskf.P[0:3, 0:3] += np.eye(3) * max(100.0, nu_p_norm ** 2)
                        eskf.P[3:6, 3:6] += np.eye(3) * 0.5
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                else:
                    w_eff = 1.0
                    is_coasting = True

            elif method == "hard_novg":
                if ps < 0.5:
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    _, Kv, _ = eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                    kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                    kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                    kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))
                else:
                    w_eff = 1.0
                    is_coasting = True

            elif method == "hard_vg":
                if ps < 0.5:
                    eskf.update_gnss_pos(z_p, [r_pos0] * 3)
                    if vel_step_ok:
                        _, Kv, _ = eskf.update_gnss_vel(z_v, [r_vel0] * 3)
                        kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                        kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                        kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))
                else:
                    w_eff = 1.0
                    is_coasting = True

            elif method == "soft_vg":
                # Permanent soft mitigation (2-epoch persistence to ignore 1s isolated spikes)
                if ps >= 0.5:
                    consec_alarm += 1
                    if consec_alarm >= 2:
                        in_mitigation = True
                else:
                    consec_alarm = 0
                ps_eff = max(ps, p_hi) if in_mitigation else ps
                w_eff = float(np.clip((ps_eff - p_lo) / (p_hi - p_lo), 0.0, 1.0))
                Rp = np.full(3, r_pos0 * soft_weight(ps_eff, p_lo=p_lo, p_hi=p_hi, lam=lam_p))
                Rv = np.full(3, r_vel0 * soft_weight(ps_eff, p_lo=p_lo, p_hi=p_hi, lam=lam_v))
                eskf.update_gnss_pos(z_p, Rp)
                if vel_step_ok:
                    _, Kv, _ = eskf.update_gnss_vel(z_v, Rv)
                    kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                    kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                    kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))
                if w_eff >= 0.5:
                    is_coasting = True

            elif method == "soft_vg_re":
                if ps >= 0.5:
                    consec_alarm += 1
                    if consec_alarm >= 2:
                        in_mitigation = True
                    reacq_clear_cnt = 0
                    reacq_nu_hist.clear()
                else:
                    consec_alarm = 0

                if in_mitigation:
                    # Safe post-attack re-acquisition requires:
                    #   (1) detector clear (ps < p_lo),
                    #   (2) velocity consistency under coasted covariance S_v,
                    #   (3) stationary position residual (both low spread AND near-zero drift slope
                    #       so ongoing constant-rate pull-offs cannot falsely re-acquire!).
                    Sv_re = eskf.P[3:6, 3:6] + np.diag([r_vel0] * 3)
                    d2_v_re = float(nu_v_pre @ np.linalg.solve(Sv_re, nu_v_pre))
                    vel_re_ok = (d2_v_re <= 25.0) or (nu_v_norm <= max(vg_thresh, 1.2))
                    if ps < p_lo and vel_re_ok:
                        reacq_clear_cnt += 1
                        reacq_nu_hist.append(nu_p_norm)
                        if len(reacq_nu_hist) > reengage_win:
                            reacq_nu_hist.pop(0)
                        if reacq_clear_cnt >= reengage_win:
                            nu_arr = np.asarray(reacq_nu_hist, dtype=float)
                            nu_std = float(np.std(nu_arr))
                            nu_slope = abs(float(nu_arr[-1] - nu_arr[0])) / max(len(nu_arr) - 1, 1)
                            if nu_std < reengage_std and nu_slope < reengage_slope:
                                in_mitigation = False
                                reacq_fired = True
                                eskf.P[0:3, 0:3] += np.eye(3) * max(100.0, nu_p_norm ** 2)
                                eskf.P[3:6, 3:6] += np.eye(3) * max(0.5, nu_v_norm ** 2)
                                reacq_nu_hist.clear()
                                reacq_clear_cnt = 0
                    else:
                        reacq_clear_cnt = 0
                        reacq_nu_hist.clear()

                ps_eff = max(ps, p_hi) if in_mitigation else ps
                w_eff = float(np.clip((ps_eff - p_lo) / (p_hi - p_lo), 0.0, 1.0))
                Rp = np.full(3, r_pos0 * soft_weight(ps_eff, p_lo=p_lo, p_hi=p_hi, lam=lam_p))
                Rv = np.full(3, r_vel0 * soft_weight(ps_eff, p_lo=p_lo, p_hi=p_hi, lam=lam_v))
                eskf.update_gnss_pos(z_p, Rp)
                if vel_step_ok or reacq_fired:
                    _, Kv, _ = eskf.update_gnss_vel(z_v, Rv)
                    kv_n = float(np.linalg.norm(Kv[3:6, :], ord=2))
                    kba_n = float(np.linalg.norm(Kv[9:12, :], ord=2))
                    kth_n = float(np.linalg.norm(Kv[6:9, :], ord=2))
                if w_eff >= 0.5:
                    is_coasting = True
            else:
                raise ValueError(f"Unknown method: {method}")

            # Air-data dead reckoning (ADR) fallback aiding during GNSS-rejected coasting
            # Applied identically to ALL coasting methods (cusum, hard_novg, hard_vg,
            # soft_vg, soft_vg_re, oracle) for a 100% fair comparison!
            if use_airdata_coasting and is_coasting:
                eskf.update_airdata_vel(z_v_adr, r_adr=r_adr)

            if trace is not None:
                trace["p_err"][g] = float(np.linalg.norm(eskf.p[0:2] - traj.p[i, 0:2]))
                trace["v_err"][g] = float(np.linalg.norm(eskf.v[0:2] - traj.v3[i, 0:2]))
                trace["ba_err"][g] = float(np.linalg.norm(eskf.ba - sensors.b_a[i]))
                phi_h, th_h, _ = quat_to_euler(eskf.q)
                trace["tilt_err_deg"][g] = float(np.rad2deg(
                    np.hypot(phi_h - traj.phi[i], th_h - traj.theta[i])
                ))
                trace["nu_v_norm"][g] = nu_v_norm
                trace["nu_p_norm"][g] = nu_p_norm
                trace["p_spoof"][g] = ps
                trace["w_eff"][g] = w_eff
                trace["vel_gated"][g] = (not vel_step_ok)
                trace["reacq_event"][g] = reacq_fired
                trace["kv_norm"][g] = kv_n
                trace["kba_norm"][g] = kba_n
                trace["kth_norm"][g] = kth_n
            g += 1

        p_hist[i] = eskf.p
        v_hist[i] = eskf.v

    return p_hist, v_hist, trace
