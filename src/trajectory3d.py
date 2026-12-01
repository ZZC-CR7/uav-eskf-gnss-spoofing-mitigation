# -*- coding: utf-8 -*-
"""Full 3D fixed-wing UAV trajectory generator with coordinated banked turns
and horizontal wind field (NED frame).

Produces exact ground-truth kinematics at IMU rate (100 Hz):
  - Position p_n (N, E, D) [m]
  - Velocity v_n (vN, vE, vD) [m/s]
  - Acceleration a_n (aN, aE, aD) [m/s^2]
  - Attitude Euler angles (roll phi, pitch theta, yaw psi) [rad]
    and unit quaternion q_bn (body FRD -> navigation NED, scalar-first [w,x,y,z])
  - Exact body-frame specific force f_b = R_nb @ (a_n - g_n) [m/s^2]
  - Exact body-frame angular rate omega_b [rad/s]
  - Ambient horizontal wind field w_n = [wN, wE] (steady + OU turbulence gusts)
"""
import numpy as np

G_NED = np.array([0.0, 0.0, 9.80665])


def euler_to_rotmat(phi, theta, psi):
    """Rotation matrix R_bn (body FRD -> NED) from ZYX Euler angles."""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    return np.array([
        [cth * cps, sph * sth * cps - cph * sps, cph * sth * cps + sph * sps],
        [cth * sps, sph * sth * sps + cph * cps, cph * sth * sps - sph * cps],
        [-sth,      sph * cth,                   cph * cth],
    ], dtype=float)


def euler_to_quat(phi, theta, psi):
    """Unit quaternion q_bn = [w, x, y, z] (body FRD -> NED) from ZYX Euler."""
    cph, sph = np.cos(0.5 * phi), np.sin(0.5 * phi)
    cth, sth = np.cos(0.5 * theta), np.sin(0.5 * theta)
    cps, sps = np.cos(0.5 * psi), np.sin(0.5 * psi)
    q = np.array([
        cph * cth * cps + sph * sth * sps,
        sph * cth * cps - cph * sth * sps,
        cph * sth * cps + sph * cth * sps,
        cph * cth * sps - sph * sth * cps,
    ], dtype=float)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q):
    """Convert scalar-first unit quaternion [w, x, y, z] to 3x3 R_bn."""
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def quat_to_euler(q):
    """Convert scalar-first unit quaternion [w, x, y, z] to (phi, theta, psi)."""
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    phi = np.arctan2(sinr, cosr)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    theta = np.arcsin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    psi = np.arctan2(siny, cosy)
    return phi, theta, psi


def quat_mul(q1, q2):
    """Hamilton product of two scalar-first quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def rotvec_to_quat(rv):
    """Exact exponential map from 3D rotation vector to unit quaternion."""
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        q = np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=float)
        return q / np.linalg.norm(q)
    half = 0.5 * ang
    s = np.sin(half) / ang
    return np.array([np.cos(half), rv[0] * s, rv[1] * s, rv[2] * s], dtype=float)


class Trajectory3D:
    """3D fixed-wing UAV trajectory with coordinated banked turns and wind."""

    def __init__(self, dt=0.01, t_total=360.0, seed=0,
                 wind_speed=2.0, wind_gust_std=0.35, wind_tau=15.0,
                 straight_cruise=False,
                 wind_shear_step=0.0, wind_shear_t=180.0, wind_shear_dur=15.0):
        self.dt = dt
        self.t_total = t_total
        self.n = int(round(t_total / dt))
        self.t = np.arange(self.n) * dt
        rng = np.random.default_rng(seed)

        # Smooth altitude profile (cruise ~100 m AGL, gentle climb/descent +-4 m)
        alt_phase = rng.uniform(0.0, 2.0 * np.pi)
        self.pD = -100.0 + 4.0 * np.sin(2.0 * np.pi * self.t / 120.0 + alt_phase)
        self.vD = (4.0 * 2.0 * np.pi / 120.0) * np.cos(2.0 * np.pi * self.t / 120.0 + alt_phase)
        self.aD = -(4.0 * (2.0 * np.pi / 120.0) ** 2) * np.sin(2.0 * np.pi * self.t / 120.0 + alt_phase)

        # Horizontal wind field: steady ambient wind + Ornstein-Uhlenbeck gusts
        wind_dir = rng.uniform(0.0, 2.0 * np.pi)
        w0 = wind_speed * np.array([np.cos(wind_dir), np.sin(wind_dir)])
        self.wind = np.zeros((self.n, 2), dtype=float)
        gust = np.zeros(2, dtype=float)
        if wind_gust_std > 0.0:
            alpha_ou = np.exp(-dt / wind_tau)
            sigma_step = wind_gust_std * np.sqrt(1.0 - alpha_ou ** 2)
            for i in range(self.n):
                gust = alpha_ou * gust + sigma_step * rng.standard_normal(2)
                self.wind[i] = w0 + gust
        else:
            self.wind[:] = w0
        # Optional benign non-stationary horizontal wind-shear front (smooth cosine ramp)
        if wind_shear_step > 0.0:
            shear_dir = rng.uniform(0.0, 2.0 * np.pi)
            du = wind_shear_step * np.array([np.cos(shear_dir), np.sin(shear_dir)])
            tau = np.clip((self.t - wind_shear_t) / max(wind_shear_dur, 1e-3), 0.0, 1.0)
            profile = 0.5 * (1.0 - np.cos(np.pi * tau))
            self.wind += profile[:, None] * du[None, :]
        self.wind_speed_nom = float(wind_speed)

        # Air-relative maneuver script (proper deg/s -> rad/s!)
        # Fixed-wing cruise around 16 m/s with straight legs, 90-deg turns, loiters
        v_air = 16.0
        psi = rng.uniform(0.0, 2.0 * np.pi)
        seg_types = (["straight"] * 7 if straight_cruise
                     else ["straight", "turn", "circle", "straight", "turn", "circle", "straight"])
        segments = []
        for st in seg_types:
            dur = rng.uniform(42.0, 58.0)
            if st == "straight":
                segments.append((16.0 + rng.uniform(-1.5, 1.5), 0.0, dur))
            elif st == "turn":
                # 90-deg turn over 9-12 s -> ~7.5-10 deg/s (realistic ~15-20 deg bank)
                rate_deg = rng.choice([-10.0, 10.0, -12.0, 12.0])
                t_turn = 90.0 / abs(rate_deg)
                segments.append((16.0, np.deg2rad(rate_deg), t_turn))
                segments.append((16.0, 0.0, max(5.0, dur - t_turn)))
            else:  # circular loiter (~8 deg/s -> radius ~115 m, ~13 deg bank)
                rate_deg = rng.choice([-8.0, 8.0, -10.0, 10.0])
                segments.append((16.0, np.deg2rad(rate_deg), dur))

        t_seg = 0.0
        seg_list = []
        for vc, pr, dur in segments:
            seg_list.append((t_seg, vc, pr))
            t_seg += dur
        n_seg = len(seg_list)

        v_air_arr = np.empty(self.n)
        psi_arr = np.empty(self.n)
        psidot_arr = np.empty(self.n)
        phi_arr = np.empty(self.n)
        theta_arr = np.empty(self.n)

        psidot = 0.0
        phi = 0.0
        tau_v = 2.5
        tau_r = 1.2
        tau_phi = 0.8
        k = 0
        for i in range(self.n):
            t = self.t[i]
            while k < n_seg - 1 and t >= seg_list[k + 1][0]:
                k += 1
            v_cmd, pr_cmd = seg_list[k][1], seg_list[k][2]
            v_air = v_air + (v_cmd - v_air) * (dt / tau_v)
            psidot = psidot + (pr_cmd - psidot) * (dt / tau_r)
            psi = psi + psidot * dt
            # Coordinated banked turn roll angle: tan(phi) = v_air * psidot / g
            phi_cmd = np.arctan(np.clip(v_air * psidot / G_NED[2], -0.6, 0.6))
            phi = phi + (phi_cmd - phi) * (dt / tau_phi)
            # Flight-path pitch angle from climb rate
            theta = np.arctan2(-self.vD[i], max(v_air, 1.0))

            v_air_arr[i] = v_air
            psi_arr[i] = psi
            psidot_arr[i] = psidot
            phi_arr[i] = phi
            theta_arr[i] = theta

        # True ground velocity = air velocity vector + horizontal wind
        vN_arr = v_air_arr * np.cos(psi_arr) + self.wind[:, 0]
        vE_arr = v_air_arr * np.sin(psi_arr) + self.wind[:, 1]

        # Integrate position via trapezoidal rule so dp/dt == v exactly
        pN_arr = np.zeros(self.n)
        pE_arr = np.zeros(self.n)
        pN_arr[1:] = np.cumsum(0.5 * (vN_arr[:-1] + vN_arr[1:]) * dt)
        pE_arr[1:] = np.cumsum(0.5 * (vE_arr[:-1] + vE_arr[1:]) * dt)

        # True inertial NED acceleration consistent with v(t)
        aN_arr = np.gradient(vN_arr, dt)
        aE_arr = np.gradient(vE_arr, dt)

        self.pN, self.pE = pN_arr, pE_arr
        self.v_air = v_air_arr
        self.phi, self.theta, self.psi = phi_arr, theta_arr, psi_arr
        self.p = np.stack([pN_arr, pE_arr, self.pD], axis=1)
        self.v3 = np.stack([vN_arr, vE_arr, self.vD], axis=1)
        self.a3 = np.stack([aN_arr, aE_arr, self.aD], axis=1)

        # Exact quaternions and body-frame specific force + angular rate
        # Using consecutive quaternion differences so strapdown integration
        # recovers exact attitude without Euler-rate discretization error!
        self.q_bn = np.empty((self.n, 4), dtype=float)
        self.f_b_true = np.empty((self.n, 3), dtype=float)
        self.omega_b_true = np.zeros((self.n, 3), dtype=float)

        for i in range(self.n):
            q = euler_to_quat(phi_arr[i], theta_arr[i], psi_arr[i])
            if i > 0 and np.dot(q, self.q_bn[i - 1]) < 0.0:
                q = -q
            self.q_bn[i] = q
            R_bn = quat_to_rotmat(q)
            self.f_b_true[i] = R_bn.T @ (self.a3[i] - G_NED)

        # Exact discrete body angular velocity: q_{i} = q_{i-1} * exp(0.5 * omega * dt)
        for i in range(1, self.n):
            q_prev = self.q_bn[i - 1]
            q_inv = np.array([q_prev[0], -q_prev[1], -q_prev[2], -q_prev[3]])
            dq = quat_mul(q_inv, self.q_bn[i])
            if dq[0] < 0.0:
                dq = -dq
            vnorm = float(np.linalg.norm(dq[1:4]))
            if vnorm < 1e-12:
                self.omega_b_true[i] = 2.0 * dq[1:4] / dt
            else:
                ang = 2.0 * np.arctan2(vnorm, dq[0])
                self.omega_b_true[i] = (ang / (vnorm * dt)) * dq[1:4]
        self.omega_b_true[0] = self.omega_b_true[1]
