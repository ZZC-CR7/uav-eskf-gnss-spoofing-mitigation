# -*- coding: utf-8 -*-
"""3D strapdown sensor simulation + pull-off spoofing injector (step & smooth ramp).

Supports three realistic IMU grades (consumer MEMS, industrial MEMS, tactical),
first-order Gauss-Markov accelerometer & gyroscope biases, 1 Hz GNSS position +
NED velocity, 10 Hz barometer, 10 Hz magnetometer yaw, and 10 Hz Pitot airspeed.
"""
import numpy as np

IMU_GRADES = {
    # Realistic consumer MEMS (Pixhawk/MPU-6000/ICM-42688 class)
    "mems_consumer": dict(
        accel_bias0=0.05,         # m/s^2 initial bias std
        accel_bias_gm=0.015,      # m/s^2 steady-state GM bias std
        accel_tau=300.0,          # s GM correlation time
        accel_noise=0.05,         # m/s^2 per-sample white noise (100 Hz)
        gyro_bias0_deg=0.08,      # deg/s initial gyro bias std
        gyro_bias_gm_deg=0.015,   # deg/s steady-state GM bias std
        gyro_tau=300.0,           # s GM correlation time
        gyro_noise_deg=0.10,      # deg/s per-sample white noise (100 Hz)
    ),
    # Industrial MEMS (ADIS16470 / STIM300-low class)
    "mems_industrial": dict(
        accel_bias0=0.02,
        accel_bias_gm=0.005,
        accel_tau=600.0,
        accel_noise=0.02,
        gyro_bias0_deg=0.02,
        gyro_bias_gm_deg=0.004,
        gyro_tau=600.0,
        gyro_noise_deg=0.03,
    ),
    # Tactical grade (HG1700 / FOG class)
    "tactical": dict(
        accel_bias0=0.005,
        accel_bias_gm=0.001,
        accel_tau=1800.0,
        accel_noise=0.008,
        gyro_bias0_deg=0.003,
        gyro_bias_gm_deg=0.0008,
        gyro_tau=1800.0,
        gyro_noise_deg=0.008,
    ),
}


def _gauss_markov_3d(n, dt, init_std, gm_std, tau, rng):
    """First-order Gauss-Markov bias process for 3 axes."""
    b = np.zeros((n, 3), dtype=float)
    b[0] = init_std * rng.uniform(-1.0, 1.0, 3)
    phi = np.exp(-dt / tau)
    q_step = gm_std * np.sqrt(1.0 - phi * phi)
    for i in range(1, n):
        b[i] = phi * b[i - 1] + q_step * rng.standard_normal(3)
    return b


class Sensors3D:
    """Multi-sensor measurements for a 3D UAV trajectory."""

    def __init__(self, traj, seed=0, imu_grade="mems_consumer",
                 gnss_pos_sigma=2.5,       # m (1 Hz N,E,D)
                 gnss_vel_sigma=0.10,      # m/s (1 Hz N,E,D)
                 baro_sigma=1.2,           # m (10 Hz altitude)
                 head_sigma_deg=1.0,       # deg (10 Hz tilt-compensated mag yaw)
                 airspeed_sigma=0.30,      # m/s (10 Hz Pitot airspeed)
                 gnss_rate=1.0, baro_rate=10.0, head_rate=10.0, airspeed_rate=10.0):
        self.traj = traj
        self.dt = traj.dt
        self.seed = seed
        self.imu_grade = imu_grade
        self.gnss_pos_sigma = gnss_pos_sigma
        self.gnss_vel_sigma = gnss_vel_sigma
        self.baro_sigma = baro_sigma
        self.head_sigma_rad = np.deg2rad(head_sigma_deg)
        self.airspeed_sigma = airspeed_sigma

        rng = np.random.default_rng(seed + 10007)
        self.rng = rng
        n = traj.n
        dt = traj.dt
        gcfg = IMU_GRADES[imu_grade]
        self.imu_cfg = gcfg

        # 3-axis accelerometer bias (Gauss-Markov) + white noise (body FRD)
        self.b_a = _gauss_markov_3d(
            n, dt, gcfg["accel_bias0"], gcfg["accel_bias_gm"], gcfg["accel_tau"], rng
        )
        self.f_meas = traj.f_b_true + self.b_a + gcfg["accel_noise"] * rng.standard_normal((n, 3))

        # 3-axis gyroscope bias (Gauss-Markov) + white noise (body FRD, rad/s)
        self.b_g = _gauss_markov_3d(
            n, dt,
            np.deg2rad(gcfg["gyro_bias0_deg"]),
            np.deg2rad(gcfg["gyro_bias_gm_deg"]),
            gcfg["gyro_tau"], rng
        )
        self.omega_meas = (
            traj.omega_b_true
            + self.b_g
            + np.deg2rad(gcfg["gyro_noise_deg"]) * rng.standard_normal((n, 3))
        )

        # GNSS at gnss_rate (1 Hz): position + NED velocity
        step_g = max(1, int(round(1.0 / (gnss_rate * dt))))
        self.gnss_idx = np.arange(0, n, step_g)
        self.gnss_p = traj.p[self.gnss_idx] + gnss_pos_sigma * rng.standard_normal((len(self.gnss_idx), 3))
        self.gnss_v = traj.v3[self.gnss_idx] + gnss_vel_sigma * rng.standard_normal((len(self.gnss_idx), 3))
        self.gnss_p_spoofed = self.gnss_p.copy()
        self.gnss_v_spoofed = self.gnss_v.copy()
        self.attack_mask_gnss = np.zeros(len(self.gnss_idx), dtype=bool)
        self.i_attack = n
        self.i_end = n
        self.v_pull = 0.0
        self.a_pull = 0.0
        self.attack_type = "benign"

        # Barometer (10 Hz, Down channel, unaffected by GNSS spoofing)
        step_b = max(1, int(round(1.0 / (baro_rate * dt))))
        self.baro_idx = np.arange(0, n, step_b)
        self.baro_d = traj.pD[self.baro_idx] + baro_sigma * rng.standard_normal(len(self.baro_idx))

        # Magnetometer heading (10 Hz, yaw in rad, unaffected by GNSS spoofing)
        step_h = max(1, int(round(1.0 / (head_rate * dt))))
        self.head_idx = np.arange(0, n, step_h)
        self.head_meas = traj.psi[self.head_idx] + self.head_sigma_rad * rng.standard_normal(len(self.head_idx))

        # Pitot true airspeed (10 Hz, air-relative speed, unaffected by GNSS spoofing)
        step_a = max(1, int(round(1.0 / (airspeed_rate * dt))))
        self.airspeed_idx = np.arange(0, n, step_a)
        self.airspeed = traj.v_air[self.airspeed_idx] + airspeed_sigma * rng.standard_normal(len(self.airspeed_idx))

    def inject_step_pulloff(self, t_attack=120.0, t_end=300.0, v_pull=1.0,
                            direction_deg=None, relative_to_heading=False,
                            body_track=False):
        """Constant-velocity (linear-position-ramp) pull-off spoofing.

        When body_track=False (default): constant NED pull vector u.
          Position offset: delta_p(t) = v_pull * (t - t_attack) * u
          Velocity offset: delta_v(t) = v_pull * u
        When body_track=True: kinematically consistent body-aligned pull vector
          u(t) = [cos(psi(t) + delta_theta), sin(psi(t) + delta_theta)],
          delta_v(t) = v_pull * u(t), delta_p(t) = integral_{t_a}^t delta_v(s) ds.
        At t >= t_end, spoofing ceases and GNSS returns cleanly to true signal.
        """
        traj, dt = self.traj, self.dt
        i0 = int(round(t_attack / dt))
        i1 = min(int(round(t_end / dt)), traj.n)
        g0 = int(np.searchsorted(self.gnss_idx, i0))
        g1 = int(np.searchsorted(self.gnss_idx, i1))

        self.gnss_p_spoofed = self.gnss_p.copy()
        self.gnss_v_spoofed = self.gnss_v.copy()
        if body_track:
            rel_rad = np.deg2rad(0.0 if direction_deg is None else direction_deg)
            ang = traj.psi[i0] + rel_rad
            # Exact trapezoidal integration at IMU rate for 100% kinematic consistency
            p_off = np.zeros(2, dtype=float)
            prev_i = i0
            for g in range(g0, g1):
                cur_i = int(self.gnss_idx[g])
                if cur_i > prev_i:
                    angs = traj.psi[prev_i:cur_i + 1] + rel_rad
                    vx_off = v_pull * np.cos(angs)
                    vy_off = v_pull * np.sin(angs)
                    p_off[0] += float(np.trapezoid(vx_off, dx=dt))
                    p_off[1] += float(np.trapezoid(vy_off, dx=dt))
                    prev_i = cur_i
                a_cur = traj.psi[cur_i] + rel_rad
                self.gnss_p_spoofed[g, 0:2] += p_off
                self.gnss_v_spoofed[g, 0:2] += v_pull * np.array([np.cos(a_cur), np.sin(a_cur)])
        else:
            if direction_deg is None:
                ang = self.rng.uniform(0.0, 2.0 * np.pi)
            elif relative_to_heading:
                ang = traj.psi[i0] + np.deg2rad(direction_deg)
            else:
                ang = np.deg2rad(direction_deg)
            u = np.array([np.cos(ang), np.sin(ang)])
            for g in range(g0, g1):
                tau = (self.gnss_idx[g] - i0) * dt
                self.gnss_p_spoofed[g, 0:2] += (v_pull * tau) * u
                self.gnss_v_spoofed[g, 0:2] += v_pull * u

        self.attack_mask_gnss = np.zeros(len(self.gnss_idx), dtype=bool)
        self.attack_mask_gnss[g0:g1] = True
        self.i_attack, self.i_end = i0, i1
        self.g_attack, self.g_end = g0, g1
        self.v_pull = float(v_pull)
        self.a_pull = 0.0
        self.attack_type = "step"
        self.pull_dir_rad = float(ang)
        return self

    def inject_ramp_pulloff(self, t_attack=120.0, t_end=300.0, a_pull=0.05,
                            v_cap=2.0, direction_deg=None, relative_to_heading=False):
        """Smooth-ramp (gradual acceleration) pull-off spoofing.

        No instantaneous velocity discontinuity at t_attack:
          v_off(tau) = min(a_pull * tau, v_cap)
          p_off(tau) = integral_0^tau v_off(s) ds
        Tests gradual adversarial pull-offs that evade epoch-1 velocity step checks!
        """
        traj, dt = self.traj, self.dt
        i0 = int(round(t_attack / dt))
        i1 = min(int(round(t_end / dt)), traj.n)
        if direction_deg is None:
            ang = self.rng.uniform(0.0, 2.0 * np.pi)
        elif relative_to_heading:
            ang = traj.psi[i0] + np.deg2rad(direction_deg)
        else:
            ang = np.deg2rad(direction_deg)
        u = np.array([np.cos(ang), np.sin(ang)])

        g0 = int(np.searchsorted(self.gnss_idx, i0))
        g1 = int(np.searchsorted(self.gnss_idx, i1))
        t_cap = v_cap / a_pull if a_pull > 0 else np.inf

        self.gnss_p_spoofed = self.gnss_p.copy()
        self.gnss_v_spoofed = self.gnss_v.copy()
        for g in range(g0, g1):
            tau = (self.gnss_idx[g] - i0) * dt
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
        self.i_attack, self.i_end = i0, i1
        self.g_attack, self.g_end = g0, g1
        self.v_pull = float(v_cap)
        self.a_pull = float(a_pull)
        self.attack_type = "ramp"
        self.pull_dir_rad = float(ang)
        return self
