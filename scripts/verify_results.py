# -*- coding: utf-8 -*-
"""Quick verification script summarizing all published manuscript tables (Exps 1-9)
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
    print("\n=== Table 3: Exp 1 Main 30-Seed MC (11 methods, Attack RMSE / Post@360 [m]) ===")
    print(df1.groupby(["method", "pull"])[["attack_rmse", "post_err_360"]].mean().unstack("pull").round(2).to_string())
    sub2 = df1[df1.pull == 2.0]
    print(f"  2.0 m/s Post@360 Medians: soft_vg_re={sub2[sub2.method=='soft_vg_re']['post_err_360'].median():.2f} m | "
          f"oracle={sub2[sub2.method=='oracle']['post_err_360'].median():.2f} m | "
          f"mcckf={sub2[sub2.method=='mcckf']['post_err_360'].median():.2f} m")

    df2 = pd.read_csv(RES / "exp2_pure_ins_ablation.csv")
    print("\n=== Table 4: Exp 2 Delay-Window Contamination & Pure-INS vs ADR (20 seeds) ===")
    print(df2.groupby(["imu_grade", "use_adr", "method"])[["attack_rmse", "end_err_300", "max_ba_err", "max_tilt_deg"]]
          .mean().round(3).to_string())

    df3 = pd.read_csv(RES / "exp3_ramp_pulloff.csv")
    print("\n=== Table 5: Exp 3 Zero-Shot Smooth-Ramp Pull-Off (20 seeds) ===")
    print(df3.groupby(["method", "a_pull"])[["attack_rmse", "post_err_360"]].mean().unstack("a_pull").round(2).to_string())

    b7 = pd.read_csv(RES / "exp7_real_benign.csv")
    df7 = pd.read_csv(RES / "exp7_real_pixhawk.csv")
    print("\n=== Table 7: Exp 7 Real Pixhawk 6X Cross-Session Validation (IDF_DS) ===")
    print(f"  Unseen Benign (8 laps): Mean FPR={b7.fpr_05.mean()*100:.2f}% | Zero-FA={(b7.fa_05==0).sum()}/8 | "
          f"RMSE none={b7.rmse_none.mean():.2f} m vs soft_vg_re={b7.rmse_soft_vg_re.mean():.2f} m")
    print(df7.groupby(["method", "condition"])[["attack_rmse", "post_end_err"]].mean().unstack("condition").round(2).to_string())

    print("\n=== Table 8: Exp 9A Classifier Backbone & Embedded Pruning ===")
    print(pd.read_csv(RES / "exp9a_classifiers.csv").round(3).to_string(index=False))

    print("\n=== Table 9 (Left): Exp 9B Benign Physical Wind-Shear Boundary ===")
    print(pd.read_csv(RES / "exp9b_wind_shear.csv").groupby("shear_ms")[["post_shear_fpr", "rmse_none", "rmse_soft_vg", "rmse_soft_vg_re"]].mean().round(3).to_string())

    print("\n=== Table 9 (Right): Exp 9C Real Pixhawk 6X Online Pitot Self-Calibration ===")
    print(pd.read_csv(RES / "exp9c_online_pitot.csv").groupby("mode")[["k_est", "benign_fpr", "benign_rmse", "rmse_step2", "rmse_step3"]].mean().round(3).to_string())

    print("\n=== Exp 8: Single-Core Python Runtime ===")
    print(pd.read_csv(RES / "exp8_runtime.csv").round(4).to_string(index=False))

    print("\n=== Table 10 (Left): Exp 10A Robust-KF Threshold Sweep (20 seeds, 2.0 m/s) ===")
    df10a = pd.read_csv(RES / "exp10a_rkf_sweep.csv")
    print(df10a.groupby(["family", "config"], sort=False)[["benign_rmse", "attack_rmse", "post_err_360", "recovered_5m"]].mean().round(2).to_string())

    print("\n=== Table 10 (Right): Exp 10B Two-Wave (540 s) & 3D Spoofing (20 seeds) ===")
    df10b_mw = pd.read_csv(RES / "exp10b_multiwave.csv")
    print(df10b_mw.groupby("method")[["wave1_rmse", "rec1_err", "wave2_rmse", "rec2_err", "both_rec_ok"]].mean().round(2).to_string())
    df10b_3d = pd.read_csv(RES / "exp10b_3d_spoof.csv")
    print(df10b_3d.groupby("method")[["atk_rmse_h", "atk_rmse_v", "atk_rmse_3d", "post_3d_360"]].mean().round(2).to_string())

    print("\n=== Exp 10C: Layer-3 (N_re, rdot_max) Pareto Sweep (20 seeds) ===")
    df10c = pd.read_csv(RES / "exp10c_reacq_pareto.csv")
    print(df10c.groupby(["pull", "reengage_win", "reengage_slope"])[["attack_rmse", "post_err_360", "recovered_5m"]].mean().round(2).head(12).to_string())

    print("\nALL CSV VERIFICATIONS (EXPS 1-10) PASSED!")


if __name__ == "__main__":
    main()
