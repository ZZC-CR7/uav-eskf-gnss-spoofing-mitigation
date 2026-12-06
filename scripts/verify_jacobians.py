# -*- coding: utf-8 -*-
"""Finite-difference verification of left-multiplicative NED attitude Jacobians
used in eskf3d.py and run_rev_ablations.py (ESKF3DExact):

  1) Yaw measurement Jacobian H_{psi,theta} = [+cos(psi)*tan(theta), +sin(psi)*tan(theta), +1]
     under R_true = Exp(dtheta) * R_hat and standard ZYX Euler convention.
  2) Global left-multiplicative attitude error-state reset Jacobian
     G_{theta,theta} = I_3 + 0.5 * [dtheta_hat]_x (Sola 2017, Sec. 7.3.3, Eq. 317)
     under Exp(dtheta^+) = Exp(dtheta) * Exp(-dtheta_hat).
"""
import sys
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from trajectory3d import quat_to_euler, quat_mul, rotvec_to_quat, quat_to_rotmat
from eskf3d import ESKF3D, wrap_pi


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


def _skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


def _quat_log_rotvec(q):
    """Exact Log map from unit quaternion [w, x, y, z] to 3D rotation vector."""
    q = np.asarray(q, dtype=float)
    if q[0] < 0.0:
        q = -q
    v = q[1:4]
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        return 2.0 * v
    angle = 2.0 * np.arctan2(nv, q[0])
    return angle * (v / nv)


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def verify_yaw_jacobian():
    phi, theta, psi = 0.2, 0.3, 0.7
    q_hat = _euler_to_quat(phi, theta, psi)

    # Central finite difference on left-multiplicative perturbation q_true = Exp(dtheta) * q_hat
    eps = 1e-6
    H_fd = np.zeros(3, dtype=float)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        q_p = quat_mul(rotvec_to_quat(d), q_hat)
        q_m = quat_mul(rotvec_to_quat(-d), q_hat)
        _, _, psi_p = quat_to_euler(q_p)
        _, _, psi_m = quat_to_euler(q_m)
        H_fd[j] = wrap_pi(psi_p - psi_m) / (2.0 * eps)

    # Analytic Jacobian actually implemented in ESKF3D.update_yaw()
    eskf = ESKF3D(np.zeros(3), np.zeros(3), q_hat)
    eskf.update_yaw(psi)
    H_code = eskf._Hy[0, 6:9].copy()

    err = float(np.max(np.abs(H_code - H_fd)))
    print("=== 1) Yaw Measurement Jacobian H_{psi,theta} (phi=0.2, theta=0.3, psi=0.7 rad) ===")
    print(f"  Finite-difference : {H_fd}")
    print(f"  ESKF3D.update_yaw : {H_code}")
    print(f"  Max abs error     : {err:.3e}")
    assert err < 1e-8, f"Yaw Jacobian mismatch: {err}"


def verify_reset_jacobian():
    dtheta_hat = np.array([0.02, 0.03, -0.01], dtype=float)
    q_inj_inv = _quat_conj(rotvec_to_quat(dtheta_hat))

    # Exact reset map: dtheta^+ = Log(Exp(dtheta) * Exp(-dtheta_hat)) evaluated around dtheta = dtheta_hat
    eps = 1e-6
    G_fd = np.zeros((3, 3), dtype=float)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        f_p = _quat_log_rotvec(quat_mul(rotvec_to_quat(dtheta_hat + d), q_inj_inv))
        f_m = _quat_log_rotvec(quat_mul(rotvec_to_quat(dtheta_hat - d), q_inj_inv))
        G_fd[:, j] = (f_p - f_m) / (2.0 * eps)

    # First-order global left-multiplicative reset Jacobian (Sola 2017, Sec. 7.3.3, Eq. 317)
    G_plus = np.eye(3) + 0.5 * _skew(dtheta_hat)
    G_minus = np.eye(3) - 0.5 * _skew(dtheta_hat)

    err_plus = float(np.max(np.abs(G_plus - G_fd)))
    err_minus = float(np.max(np.abs(G_minus - G_fd)))
    print("\n=== 2) Global Left-Multiplicative Reset Jacobian G_{theta,theta} (dtheta_hat=[0.02, 0.03, -0.01] rad) ===")
    print(f"  Finite-difference diag/off-diag max err (I + 0.5*[dth]_x) : {err_plus:.3e}  (O(||dth||^2))")
    print(f"  Wrong sign comparison           max err (I - 0.5*[dth]_x) : {err_minus:.3e}  (O(||dth||))")
    assert err_plus < 5e-4 and err_plus < err_minus * 0.05, "Reset Jacobian check failed"


if __name__ == "__main__":
    verify_yaw_jacobian()
    verify_reset_jacobian()
    print("\nALL JACOBIAN FINITE-DIFFERENCE CHECKS PASSED!")
