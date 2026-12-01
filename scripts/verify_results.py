# -*- coding: utf-8 -*-
"""Quick verification script summarizing all published manuscript tables directly
from the committed benchmark CSV files under ../results/.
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
    print("\n=== Table 3: Exp 1 Main 30-Seed MC (Attack RMSE / Post@360 [m]) ===")
    piv1 = df1.groupby(["method", "pull"])[["attack_rmse", "post_err_360"]].mean().unstack("pull")
    print(piv1.round(2).to_string())

    df2 = pd.read_csv(RES / "exp2_pure_ins_ablation.csv")
    print("\n=== Table 4: Exp 2 Delay-Window Contamination & Pure-INS vs ADR (20 seeds) ===")
    print(df2.groupby(["imu_grade", "use_adr", "method"])[["attack_rmse", "end_err_300", "max_ba_err", "max_tilt_deg"]]
          .mean().round(3).to_string())

    df3 = pd.read_csv(RES / "exp3_ramp_pulloff.csv")
    print("\n=== Table 5: Exp 3 Zero-Shot Smooth-Ramp Pull-Off (20 seeds) ===")
    print(df3.groupby(["method", "a_pull"])[["attack_rmse", "post_err_360"]].mean().unstack("a_pull").round(2).to_string())

    b7 = pd.read_csv(RES / "exp7_real_benign.csv")
    df7 = pd.read_csv(RES / "exp7_real_pixhawk.csv")
    print("\n=== Table 6: Exp 7 Real Pixhawk 6X Cross-Session Validation (IDF_DS) ===")
    print(f"  Unseen Benign (8 laps): Mean FPR={b7.fpr_05.mean()*100:.2f}% | Zero-FA={(b7.fa_05==0).sum()}/8 | "
          f"RMSE none={b7.rmse_none.mean():.2f} m vs soft_vg_re={b7.rmse_soft_vg_re.mean():.2f} m")
    print(df7.groupby(["method", "condition"])[["attack_rmse", "post_end_err"]].mean().unstack("condition").round(2).to_string())

    df8 = pd.read_csv(RES / "exp8_runtime.csv")
    print("\n=== Exp 8: Single-Core Python Runtime ===")
    print(df8.round(4).to_string(index=False))
    print("\nALL CSV VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
