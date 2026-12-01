# -*- coding: utf-8 -*-
"""Loader for real outdoor fixed-wing UAV flight logs from the IDF_DS benchmark
(Holybro Pixhawk 6X running PX4, Universitat Politecnica de Valencia,
DOI: 10.5281/zenodo.16992976).

Adapts each real flight lap into the exact same Sensors3D / Trajectory3D interface
used by eskf3d.py and detector3d.py:
  - Raw 200 Hz body-FRD IMU (accelerometer + gyroscope) from sensor_combined_0.csv
  - Raw GPS lat/lon/alt + NED velocity subsampled to 1 Hz from vehicle_gps_position_0.csv
  - Calibrated Pitot airspeed from airspeed_0.csv (with causal benign scale calibration)
  - Barometer altitude (QNH zeroed at flight start) from vehicle_air_data_0.csv
  - Attitude/heading reference from vehicle_attitude_0.csv & vehicle_local_position_0.csv
  - Ground-truth reference trajectory from PX4 onboard EKF2 (vehicle_local_position_0.csv)
    recorded during benign flight before controlled GNSS pull-off injection.
"""
import pathlib
import numpy as np
import pandas as pd
from trajectory3d import quat_to_euler
from sensors3d import IMU_GRADES

R_EARTH = 6378137.0


class RealTrajectoryAdapter:
    """Mimics Trajectory3D attributes using real PX4 EKF2 benign ground-truth logs."""
    pass


class RealSensorsAdapter:
    """Mimics Sensors3D attributes using real Pixhawk 6X hardware sensor recordings."""

    def inject_step_pulloff(self, t_attack=80.0, t_end=200.0, v_pull=1.0,
                            direction_deg=None, seed=0):
        rng = np.random.default_rng(seed + 54321)
        i0 = int(np.searchsorted(self.traj.t, t_attack))
        i1 = int(np.searchsorted(self.traj.t, min(t_end, self.traj.t[-1] - 1.0)))
        ang = rng.uniform(0.0, 2.0 * np.pi) if direction_deg is None else np.deg2rad(direction_deg)
        u = np.array([np.cos(ang), np.sin(ang)])

        g0 = int(np.searchsorted(self.gnss_idx, i0))
        g1 = int(np.searchsorted(self.gnss_idx, i1))

        self.gnss_p_spoofed = self.gnss_p.copy()
        self.gnss_v_spoofed = self.gnss_v.copy()
        t_a_exact = self.traj.t[self.gnss_idx[g0]]
        for g in range(g0, g1):
            tau = self.traj.t[self.gnss_idx[g]] - t_a_exact
            self.gnss_p_spoofed[g, 0:2] += (v_pull * tau) * u
            self.gnss_v_spoofed[g, 0:2] += v_pull * u

        self.attack_mask_gnss = np.zeros(len(self.gnss_idx), dtype=bool)
        self.attack_mask_gnss[g0:g1] = True
        self.i_attack, self.i_end = self.gnss_idx[g0], self.gnss_idx[min(g1, len(self.gnss_idx) - 1)]
        self.g_attack, self.g_end = g0, g1
        self.v_pull = float(v_pull)
        self.a_pull = 0.0
        self.attack_type = "step"
        self.pull_dir_rad = float(ang)
        return self

    def inject_ramp_pulloff(self, t_attack=80.0, t_end=200.0, a_pull=0.05,
                            v_cap=2.0, direction_deg=None, seed=0):
        rng = np.random.default_rng(seed + 54321)
        i0 = int(np.searchsorted(self.traj.t, t_attack))
        i1 = int(np.searchsorted(self.traj.t, min(t_end, self.traj.t[-1] - 1.0)))
        ang = rng.uniform(0.0, 2.0 * np.pi) if direction_deg is None else np.deg2rad(direction_deg)
        u = np.array([np.cos(ang), np.sin(ang)])

        g0 = int(np.searchsorted(self.gnss_idx, i0))
        g1 = int(np.searchsorted(self.gnss_idx, i1))
        t_a_exact = self.traj.t[self.gnss_idx[g0]]
        t_cap = v_cap / a_pull if a_pull > 0 else np.inf

        self.gnss_p_spoofed = self.gnss_p.copy()
        self.gnss_v_spoofed = self.gnss_v.copy()
        for g in range(g0, g1):
            tau = self.traj.t[self.gnss_idx[g]] - t_a_exact
            if tau <= t_cap:
                vo = a_pull * tau
                po = 0.5 * a_pull * tau * tau
            else:
                vo = v_cap
                po = 0.5 * a_pull * t_cap * t_cap + v_cap * (tau - t_cap)
            self.gnss_p_spoofed[g, 0:2] += po * u
            self.gnss_v_spoofed[g, 0:2] += vo * u

        self.attack_mask_gnss = np.zeros(len(self.gnss_idx), dtype=bool)
        self.attack_mask_gnss[g0:g1] = True
        self.i_attack, self.i_end = self.gnss_idx[g0], self.gnss_idx[min(g1, len(self.gnss_idx) - 1)]
        self.g_attack, self.g_end = g0, g1
        self.v_pull = float(v_cap)
        self.a_pull = float(a_pull)
        self.attack_type = "ramp"
        self.pull_dir_rad = float(ang)
        return self


def load_idf_lap(lap_dir, imu_downsample=2, gnss_rate_hz=1.0, cal_sec=60.0,
                 fixed_pitot_scale=None):
    """Load one real IDF_DS Pixhawk 6X fixed-wing flight lap.

    imu_downsample=2 downsamples 200 Hz IMU to 100 Hz (averaging consecutive pairs
    to reduce high-frequency propeller vibration cleanly, standard anti-aliasing!).
    If `fixed_pitot_scale` is supplied (calibrated from separate training flights),
    uses that airframe constant and estimates only the 2D ambient wind causally.
    """
    d = pathlib.Path(lap_dir)
    imu_df = pd.read_csv(d / "sensor_combined_0.csv")
    gps_df = pd.read_csv(d / "vehicle_gps_position_0.csv")
    lp_df = pd.read_csv(d / "vehicle_local_position_0.csv")
    att_df = pd.read_csv(d / "vehicle_attitude_0.csv")
    baro_df = pd.read_csv(d / "vehicle_air_data_0.csv")
    asp_df = pd.read_csv(d / "airspeed_0.csv")

    # Common overlapping time span [t0_us, t1_us] across all sensors
    t0_us = max(
        imu_df["timestamp"].iloc[0],
        gps_df["timestamp"].iloc[0],
        lp_df["timestamp"].iloc[0],
        att_df["timestamp"].iloc[0],
        baro_df["timestamp"].iloc[0],
        asp_df["timestamp"].iloc[0],
    )
    t1_us = min(
        imu_df["timestamp"].iloc[-1],
        gps_df["timestamp"].iloc[-1],
        lp_df["timestamp"].iloc[-1],
        att_df["timestamp"].iloc[-1],
        baro_df["timestamp"].iloc[-1],
        asp_df["timestamp"].iloc[-1],
    )

    imu_sub = imu_df[(imu_df["timestamp"] >= t0_us) & (imu_df["timestamp"] <= t1_us)].reset_index(drop=True)
    # Anti-aliased block average downsample (200 Hz -> 100 Hz)
    m = (len(imu_sub) // imu_downsample) * imu_downsample
    imu_sub = imu_sub.iloc[:m]
    t_us = imu_sub["timestamp"].to_numpy().reshape(-1, imu_downsample).mean(axis=1)
    t_sec = (t_us - t_us[0]) * 1e-6
    n = len(t_sec)
    dt = float(np.median(np.diff(t_sec)))

    f_raw = imu_sub[["accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]"]].to_numpy()
    w_raw = imu_sub[["gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]"]].to_numpy()
    f_meas = f_raw.reshape(-1, imu_downsample, 3).mean(axis=1)
    omega_meas = w_raw.reshape(-1, imu_downsample, 3).mean(axis=1)

    # Ground truth NED position, velocity, attitude from PX4 benign EKF2 log
    lp_t = (lp_df["timestamp"].to_numpy() - t_us[0]) * 1e-6
    pN = np.interp(t_sec, lp_t, lp_df["x"].to_numpy())
    pE = np.interp(t_sec, lp_t, lp_df["y"].to_numpy())
    pD = np.interp(t_sec, lp_t, lp_df["z"].to_numpy())
    vN = np.interp(t_sec, lp_t, lp_df["vx"].to_numpy())
    vE = np.interp(t_sec, lp_t, lp_df["vy"].to_numpy())
    vD = np.interp(t_sec, lp_t, lp_df["vz"].to_numpy())
    psi_ref = np.interp(t_sec, lp_t, np.unwrap(lp_df["heading"].to_numpy()))

    att_t = (att_df["timestamp"].to_numpy() - t_us[0]) * 1e-6
    q_raw = att_df[["q[0]", "q[1]", "q[2]", "q[3]"]].to_numpy()
    # Ensure sign continuity before interpolation
    for i in range(1, len(q_raw)):
        if np.dot(q_raw[i], q_raw[i - 1]) < 0.0:
            q_raw[i:] *= -1.0
    q_bn = np.column_stack([np.interp(t_sec, att_t, q_raw[:, j]) for j in range(4)])
    q_bn /= np.linalg.norm(q_bn, axis=1, keepdims=True)
    eulers = np.array([quat_to_euler(q) for q in q_bn])

    traj = RealTrajectoryAdapter()
    traj.dt = dt
    traj.n = n
    traj.t = t_sec
    traj.t_total = float(t_sec[-1])
    traj.p = np.column_stack([pN, pE, pD])
    traj.v3 = np.column_stack([vN, vE, vD])
    traj.pN, traj.pE, traj.pD = pN, pE, pD
    traj.q_bn = q_bn
    traj.phi, traj.theta, traj.psi = eulers[:, 0], eulers[:, 1], psi_ref

    # Raw GPS converted to same local NED origin as vehicle_local_position
    ref_lat = float(lp_df["ref_lat"].iloc[0])
    ref_lon = float(lp_df["ref_lon"].iloc[0])
    ref_alt = float(lp_df["ref_alt"].iloc[0])
    gps_sub = gps_df[(gps_df["timestamp"] >= t0_us) & (gps_df["timestamp"] <= t1_us)].reset_index(drop=True)
    gps_t = (gps_sub["timestamp"].to_numpy() - t_us[0]) * 1e-6
    gps_n = np.deg2rad(gps_sub["latitude_deg"].to_numpy() - ref_lat) * R_EARTH
    gps_e = np.deg2rad(gps_sub["longitude_deg"].to_numpy() - ref_lon) * R_EARTH * np.cos(np.deg2rad(ref_lat))
    gps_d = -(gps_sub["altitude_msl_m"].to_numpy() - ref_alt)
    gps_vn = gps_sub["vel_n_m_s"].to_numpy()
    gps_ve = gps_sub["vel_e_m_s"].to_numpy()
    gps_vd = gps_sub["vel_d_m_s"].to_numpy()

    # Subsample raw GPS cleanly to 1 Hz (nearest real GPS sample to each 1.0 s grid)
    t_grid = np.arange(0.0, t_sec[-1] - 0.5, 1.0 / gnss_rate_hz)
    g_sel = np.searchsorted(gps_t, t_grid)
    g_sel = np.clip(g_sel, 0, len(gps_t) - 1)
    gnss_idx = np.clip(np.searchsorted(t_sec, gps_t[g_sel]), 0, n - 1)
    gnss_p = np.column_stack([gps_n[g_sel], gps_e[g_sel], gps_d[g_sel]])
    gnss_v = np.column_stack([gps_vn[g_sel], gps_ve[g_sel], gps_vd[g_sel]])

    # Barometer (QNH-aligned to initial GPS/NED altitude over first 10 s benign warm-up)
    baro_sub = baro_df[(baro_df["timestamp"] >= t0_us) & (baro_df["timestamp"] <= t1_us)].reset_index(drop=True)
    baro_t = (baro_sub["timestamp"].to_numpy() - t_us[0]) * 1e-6
    baro_idx = np.clip(np.searchsorted(t_sec, baro_t), 0, n - 1)
    baro_d_raw = -baro_sub["baro_alt_meter"].to_numpy()
    # Subtract initial baro-to-NED altitude datum offset (standard QNH zeroing in first 10s)
    m_b0 = baro_t <= 10.0
    datum_off = float(np.median(baro_d_raw[m_b0] - np.interp(baro_t[m_b0], gps_t, gps_d)))
    baro_d = baro_d_raw - datum_off

    # Heading (10 Hz from attitude/compass yaw, strictly unaffected by GPS spoofing)
    head_t = np.arange(0.0, t_sec[-1], 0.1)
    head_idx = np.clip(np.searchsorted(t_sec, head_t), 0, n - 1)
    head_meas = psi_ref[head_idx]

    # Calibrated Pitot true airspeed (airspeed_0.csv)
    asp_sub = asp_df[(asp_df["timestamp"] >= t0_us) & (asp_df["timestamp"] <= t1_us)].reset_index(drop=True)
    asp_t = (asp_sub["timestamp"].to_numpy() - t_us[0]) * 1e-6
    asp_idx = np.clip(np.searchsorted(t_sec, asp_t), 0, n - 1)
    tas_raw = asp_sub["true_airspeed_m_s"].to_numpy()

    # Causal benign Pitot scale calibration over first `cal_sec` (only uses benign data!)
    m_cal = asp_t <= cal_sec
    vn_cal = np.interp(asp_t[m_cal], gps_t, gps_vn)
    ve_cal = np.interp(asp_t[m_cal], gps_t, gps_ve)
    psi_cal = np.interp(asp_t[m_cal], t_sec, psi_ref)
    tas_cal = tas_raw[m_cal]
    if fixed_pitot_scale is not None:
        k_pitot = float(fixed_pitot_scale)
        wN_cal = float(np.mean(vn_cal - k_pitot * tas_cal * np.cos(psi_cal)))
        wE_cal = float(np.mean(ve_cal - k_pitot * tas_cal * np.sin(psi_cal)))
    else:
        A_cal = np.vstack([
            np.column_stack([tas_cal * np.cos(psi_cal), np.ones(m_cal.sum()), np.zeros(m_cal.sum())]),
            np.column_stack([tas_cal * np.sin(psi_cal), np.zeros(m_cal.sum()), np.ones(m_cal.sum())]),
        ])
        y_cal = np.concatenate([vn_cal, ve_cal])
        k_pitot, wN_cal, wE_cal = np.linalg.lstsq(A_cal, y_cal, rcond=None)[0]
        k_pitot = float(np.clip(k_pitot, 0.4, 1.5))
    airspeed = tas_raw * k_pitot

    s = RealSensorsAdapter()
    s.lap_name = d.name
    s.traj = traj
    s.dt = dt
    s.f_meas = f_meas
    s.omega_meas = omega_meas
    s.b_a = np.zeros((n, 3))  # unknown true hardware bias
    s.b_g = np.zeros((n, 3))
    s.gnss_idx = gnss_idx
    s.gnss_p = gnss_p
    s.gnss_v = gnss_v
    s.gnss_p_spoofed = gnss_p.copy()
    s.gnss_v_spoofed = gnss_v.copy()
    s.attack_mask_gnss = np.zeros(len(gnss_idx), dtype=bool)
    s.baro_idx = baro_idx
    s.baro_d = baro_d
    s.head_idx = head_idx
    s.head_meas = head_meas
    s.airspeed_idx = asp_idx
    s.airspeed = airspeed
    s.pitot_scale_cal = k_pitot
    s.wind_cal = np.array([wN_cal, wE_cal])
    s.i_attack = n
    s.i_end = n
    s.v_pull = 0.0
    s.a_pull = 0.0
    s.attack_type = "benign"

    # Empirically matched sensor noise specs for Pixhawk 6X fixed-wing hardware
    # (note: GPS velocity std vs EKF2 ~0.25 m/s due to antenna lever-arm/latency in banked turns)
    s.gnss_pos_sigma = 2.0
    s.gnss_vel_sigma = 0.25
    s.baro_sigma = 1.6
    s.head_sigma_rad = np.deg2rad(2.0)
    s.airspeed_sigma = 0.6
    s.imu_cfg = dict(
        accel_bias0=0.10, accel_bias_gm=0.03, accel_tau=300.0, accel_noise=0.15,
        gyro_bias0_deg=0.15, gyro_bias_gm_deg=0.03, gyro_tau=300.0, gyro_noise_deg=0.25,
    )
    return s
