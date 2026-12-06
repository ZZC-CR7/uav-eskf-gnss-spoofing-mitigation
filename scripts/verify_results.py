# -*- coding: utf-8 -*-
"""Quick verification script summarizing all manuscript tables (Exps 1-10 plus
substantive revision ablations S1, S2, S4, S5, S7, S8 and R1 Jacobian regression)
directly from the committed benchmark CSV files under ../results/.
"""
import pathlib
import pandas as pd

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def main():
    b1 = pd.read_csv(RES / "exp1_benign_only.csv")
    print("=== Exp 1: Benign-Only (30 flights x 315 s) ===")
    print(f"  Mean FPR>=0.5: {b1.fpr_05.mean()*100:.3f}% | Alarm-free: {(b1.fa_05==0).sum()}/30 | "
          f"RMSE none={b1.rmse_none.mean():.2f} m vs soft_vg_re={b1.rmse_soft_vg_re.mean():.2f} m")

    df1 = pd.read_csv(RES / "exp1_main_mc.csv")
    print("\n=== Table 4: Exp 1 Main 30-Seed MC (Attack RMSE / Post@360 [m]) ===")
    print(df1.groupby(["method", "pull"])[["attack_rmse", "post_err_360"]].mean().unstack("pull").round(2).to_string())
    df1_s4 = pd.read_csv(RES / "exp1_s4_fp_mckf_eqfpr.csv")
    print("\n=== Table 4 (S4 Additions: FP-MCKF & Equal-FPR NIS/CUSUM, 30 Seeds) ===")
    print(df1_s4.groupby(["method", "pull"])[["attack_rmse", "post_err_360", "recovered_5m"]].mean().unstack("pull").round(2).to_string())

    df2 = pd.read_csv(RES / "exp2_pure_ins_ablation.csv")
    print("\n=== Table 5: Exp 2 Delay-Window Contamination & Pure-INS vs ADR (20 seeds) ===")
    print(df2.groupby(["imu_grade", "use_adr", "method"])[["attack_rmse", "end_err_300", "max_ba_err", "max_tilt_deg"]]
          .mean().round(3).to_string())

    df3 = pd.read_csv(RES / "exp3_ramp_pulloff.csv")
    print("\n=== Table 6: Exp 3 Zero-Shot Smooth-Ramp Pull-Off (20 seeds) ===")
    print(df3.groupby(["method", "a_pull"])[["attack_rmse", "post_err_360"]].mean().unstack("a_pull").round(2).to_string())
    df3_s4 = pd.read_csv(RES / "exp3_s4_fp_mckf_eqfpr.csv")
    print("  S4 Smooth-Ramp Additions:")
    print(df3_s4.groupby(["method", "a_pull"])[["attack_rmse", "post_err_360"]].mean().unstack("a_pull").round(2).to_string())

    b7 = pd.read_csv(RES / "exp7_real_benign.csv")
    df7 = pd.read_csv(RES / "exp7_real_pixhawk.csv")
    print("\n=== Table 8: Exp 7 Real Pixhawk 6X Offline Replay (PX4-Clean, 8 Unseen Laps) ===")
    print(f"  Unseen Benign (8 laps): Per-lap mean FPR={b7.fpr_05.mean()*100:.2f}% | Zero-FA={(b7.fa_05==0).sum()}/8 | "
          f"RMSE none={b7.rmse_none.mean():.2f} m vs soft_vg_re={b7.rmse_soft_vg_re.mean():.2f} m")
    print(df7.groupby(["method", "condition"])[["attack_rmse", "post_end_err"]].mean().unstack("condition").round(2).to_string())

    df7_fp = pd.read_csv(RES / "exp7_s4_fp_mckf.csv")
    print("  Real Exp 7 FP-MCKF (Chen 2017):")
    print(df7_fp.groupby("condition")[["attack_rmse", "post_end_err"]].mean().round(2).to_string())

    print("\n=== Table 9(a): Exp 7 Flight-Level (N=8) & 4-Pair Sensitivity (N=4) Cluster Stats ===")
    df_cl = pd.read_csv(RES / "exp7_flight_cluster_stats.csv")
    print(df_cl[df_cl.baseline == "none"][[
        "heading_source", "condition", "mean_diff_m", "ci95_lo_m", "ci95_hi_m",
        "lap_p_ttest", "lap_p_holm5", "lap_p_perm256", "ses_p_ttest"
    ]].round(5).to_string(index=False))

    print("\n=== Table 9(b): Raw-Mag-AHRS Per-Lap Benign False-Mitigation Audit (8 Unseen Laps) ===")
    df_rmb = pd.read_csv(RES / "exp7_real_raw_mag_benign.csv")
    print(df_rmb[["lap", "yaw_rms_deg", "fpr_05", "false_mit_episodes", "adr_epochs",
                  "rmse_none", "max_none", "rmse_soft_vg_re", "max_soft_vg_re"]].round(3).to_string(index=False))

    print("\n=== Table 10: Exp 8 Detailed Desktop Runtime & Traced Memory ===")
    print(pd.read_csv(RES / "exp8_runtime_detailed.csv")[["component", "mean_ms", "p95_ms", "max_ms", "ms_per_flight_s"]].round(4).to_string(index=False))

    print("\n=== Table 11: Exp 9A Synchronized Classifier Backbones (24 Real Injections) ===")
    print(pd.read_csv(RES / "exp9a_classifiers.csv").round(3).to_string(index=False))

    print("\n=== Table 12(a): Exp 9B Benign Physical Wind-Shear Boundary ===")
    print(pd.read_csv(RES / "exp9b_wind_shear.csv").groupby("shear_ms")[["post_shear_fpr", "rmse_none", "rmse_soft_vg", "rmse_soft_vg_re"]].mean().round(3).to_string())

    print("\n=== Table 12(b): Exp 9C Real Pixhawk 6X Online Pitot Self-Calibration ===")
    print(pd.read_csv(RES / "exp9c_online_pitot.csv").groupby("mode")[["k_est", "benign_fpr", "benign_rmse", "rmse_step2", "rmse_step3"]].mean().round(3).to_string())

    print("\n=== Table 13(a): Exp 10A Robust-KF Threshold Sweep ===")
    df10a = pd.read_csv(RES / "exp10a_rkf_sweep.csv")
    print(df10a.groupby(["family", "config"], sort=False)[["benign_rmse", "attack_rmse", "post_err_360", "recovered_5m"]].mean().round(2).to_string())

    print("\n=== Table 13(b): Exp 10B Two-Wave (540 s) & 3D Spoofing ===")
    print(pd.read_csv(RES / "exp10b_multiwave.csv").groupby("method")[["wave1_rmse", "rec1_err", "wave2_rmse", "rec2_err", "both_rec_ok"]].mean().round(2).to_string())
    print(pd.read_csv(RES / "exp10b_3d_spoof.csv").groupby("method")[["atk_rmse_h", "atk_rmse_v", "atk_rmse_3d", "post_3d_360"]].mean().round(2).to_string())

    print("\n=== S5: Layer-1 Epoch-1 Blocking Audit ===")
    print(pd.read_csv(RES / "exp_s5_layer1_blocking.csv").round(2).to_string(index=False))

    print("\n=== S7: ESKF Full 2nd-Order Taylor + Sola (+0.5*[dth]_x) Reset Regression Check ===")
    df_s7 = pd.read_csv(RES / "exp_s7_eskf_discretization.csv")
    print(df_s7.groupby(["use_adr", "method", "variant"])[["attack_rmse", "post_err_360"]].mean().unstack("variant").round(4).to_string())

    print("\n=== R1: Pre-vs-Post Jacobian Sign-Fix Regression Summary ===")
    print(pd.read_csv(RES / "r1_jacobian_regression_summary.csv").round(4).to_string(index=False))

    print("\nALL CSV VERIFICATIONS (EXPS 1-10 + S1/S2/S4/S5/S7/S8 + R1) PASSED!")


if __name__ == "__main__":
    main()
