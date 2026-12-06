# Air-Data-Assisted Soft-Gated 15-State 3D ESKF for Fixed-Wing UAV GNSS Spoofing Mitigation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Dataset: IDF_DS](https://img.shields.io/badge/Hardware%20Dataset-Zenodo%2016992976-0B5394.svg)](https://doi.org/10.5281/zenodo.16992976)
[![Release: v2.0-aerospace-systems](https://img.shields.io/badge/Release-v2.0--aerospace--systems-1F6FEB.svg)](CITATION.cff)

Frozen companion codebase (`v2.0-aerospace-systems`), finite-difference Jacobian checks, executed benchmark CSVs, ablation audits, and vector figure generation pipeline prepared for submission to *Aerospace Systems* (Springer Nature):

> **Mitigating Delay-Window Contamination and Post-Attack Recovery Stall in Fixed-Wing UAV 3D INS/GNSS Under Gradual Spoofing**
> **Author:** Zechuan Zhu, Nanjing University of Science and Technology ([ORCID: 0009-0003-0697-7795](https://orcid.org/0009-0003-0697-7795))
> **Contact:** `925101760350@njust.edu.cn`

---

## Architecture Overview

![Decoupled Air-Data-Assisted Soft-Gated 15-State 3D ESKF](figures/fig1_architecture.png)

This repository analyzes and mitigates three coupled failure modes in loosely coupled 3D strapdown INS/GNSS navigation under covert gradual GNSS pull-off spoofing (0.5–3.0 m/s steps and 0.02–0.10 m/s² smooth ramps):

1. **Delay-Window State Contamination (Proposition 1):** Unmitigated velocity updates accepted during finite detection latency corrupt $(\mathbf{v}, \mathbf{b}_a, \delta\boldsymbol{\theta})$ via gravity–tilt cross-covariances, driving pure-INS coasting errors **44.8% worse than unprotected tracking** on consumer MEMS IMUs (`301.14 m` vs. `207.94 m`).
2. **Cubic MEMS Coasting Barrier:** Even with zero onset contamination, unaided consumer MEMS dead reckoning accumulates `142.65 m` RMSE over 180 s due to $\frac{1}{6} g \delta b_g t^3$ gyro-bias tilt drift.
3. **Post-Attack Gain Suppression and Recovery Stall (Proposition 2):** Classic robust M-estimation and correntropy Kalman filters (Huber, IGG-III, single-step `CW-ESKF`, and Chen et al. 2017 iterative `FP-MCKF`) follow slow pull-offs and suppress position gain when authentic GNSS returns, stalling across the 60 s post-attack window at **314.94–447.86 m** in simulation (0% recovery across all tested tunings) and **166.98–722.94 m** on real Pixhawk 6X logs.

---

## Summary of Verified Results (`v2.0-aerospace-systems`, Post-R1 Jacobian Sign Fix)

All benchmarks below were re-executed after verifying left-multiplicative attitude Jacobian signs (`scripts/verify_jacobians.py`; before-vs-after audit in `results/r1_jacobian_regression_summary.csv`).

| Benchmark | Unprotected (`none`) | Huber RKF | IGG-III RKF | `CW-ESKF` / `FP-MCKF` | 1-Sided CUSUM | **Proposed (`soft_vg_re`)** | Known-Mask Ref. (`KM-Ref`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sim Benign-Only** (30 flights, FPR / RMSE) | — / 0.68 m | — | — | — | — | **0.275% / 0.86 m** (27/30 FA-free) | — |
| **Sim Step 2.0 m/s** (30 seeds, Atk / Post@360) | 207.92 / 32.74 m | 207.72 / 330.96 m | 185.45 / 314.94 m | 207.51 / 371.61 m (`FP`: 192.52 / 447.86 m) | 35.85 / 84.19 m | **35.81 / 10.99 m** (med **0.71 m**, 28/30 rec.) | 35.85 / 0.64 m |
| **Sim Zero-Shot Ramp 0.05 m/s²** (20 seeds) | 174.27 / 29.00 m | 174.27 / 291.60 m | 174.27 / 305.87 m | 174.27 / 332.12 m (`FP`: 174.27 / 433.34 m) | 174.27 / 349.77 m | **43.62 / 7.64 m** (-75.0%) | 34.91 / 0.66 m |
| **Sim Zero-Shot Ramp 0.10 m/s²** (20 seeds) | 190.83 / 30.82 m | 190.84 / 311.48 m | 190.53 / 326.12 m | 190.83 / 352.14 m (`FP`: 190.82 / 450.51 m) | 171.64 / 331.89 m | **36.72 / 7.75 m** (-80.8%) | 34.92 / 0.66 m |
| **Sim Two-Wave 540 s** (20 seeds, two 120 s waves) | 138.7 / 138.6 m | 0% dual rec. | 0% dual rec. | 0% dual rec. | 0% dual rec. | **24.04 / 26.14 m** (**100.0%** dual rec.) | 22.81 / 26.19 m |
| **Real Pixhawk 6X Step 2.0 m/s** (`PX4-Clean`, $N=8$) | 138.99 / 2.18 m | 139.01 / 93.65 m | 177.91 / 274.44 m | 139.04 / 243.60 m (`FP`: 229.99 / 548.00 m) | 51.23 / 112.38 m | **81.81 / 42.44 m** (-41.1%, lap $p=0.0012$) | 47.73 / 2.29 m |
| **Real Pixhawk 6X Step 3.0 m/s** (`PX4-Clean`, $N=8$) | 208.33 / 2.17 m | 208.39 / 166.98 m | 258.53 / 418.58 m | 208.41 / 370.56 m (`FP`: 291.39 / 722.94 m) | 51.67 / 112.87 m | **52.92 / 25.75 m** (-74.6%, lap $p=7.3\times 10^{-6}$) | 47.73 / 2.29 m |
| **Real Pixhawk 6X Step 2.0 m/s** (`Raw-Mag-AHRS`, EKF2-free online) | 139.06 / 2.38 m | 139.24 / 98.63 m | 216.45 / 326.97 m | 139.30 / 244.62 m (`FP`: 244.48 / 603.95 m) | 49.54 / 128.21 m | **116.99 / 102.74 m** (-15.9%, lap $p=0.0081$) | 45.42 / 2.45 m |
| **Real Pixhawk 6X Step 3.0 m/s** (`Raw-Mag-AHRS`, EKF2-free online) | 208.40 / 2.38 m | 208.62 / 176.55 m | 313.79 / 524.43 m | 208.78 / 372.94 m (`FP`: 344.70 / 955.14 m) | 49.54 / 128.21 m | **72.07 / 60.80 m** (-65.4%, lap $p=0.00011$) | 45.42 / 2.45 m |

*Operational boundaries explicitly disclosed in the manuscript:*
- **Benign non-stationary physical wind shear (Exp 9B):** Sustained 2.0–3.0 m/s frontal shifts induce 84.1%–90.5% FPR and `144.52–230.42 m` RMSE vs. `0.70 m` unprotected.
- **Severe benign false latching under low-rate raw-magnetometer heading (Exp 7 `Raw-Mag-AHRS`, Table 9(b)):** Benign FPR rises to 5.93% per-lap mean (only 2/8 laps zero-FA; 20.92% ADR takeover across 6 episodes in 6/8 laps), causing a prolonged benign false latch on `lap_071` (`154.01 m` RMSE, `295.22 m` peak error, `195/203 s` ADR takeover) and raising 8-lap benign mean RMSE to `24.43 m` (`3.94 m` median) versus `2.21 m` (`2.16 m` median) for `none`.
- **Desktop Python overhead (Exp 8, AMD Ryzen 9 9955HX, Python 3.12.14):** `13.34 ms/s` with 300 trees (`7.59 ms/s` with 50 depth-8 trees) and `1.89 MB` peak traced Python heap allocations (`tracemalloc` over a full 360 s flight execution, excluding interpreter baseline, total process RSS, and pre-loaded forest storage).
- **ESKF Jacobian & discretization regression checks (R1 & S7):** `scripts/verify_jacobians.py` verifies left-multiplicative yaw Jacobian $\mathbf{H}_{\psi,\theta}=[\cos\hat\psi\tan\hat\theta,\;\sin\hat\psi\tan\hat\theta,\;1]$ against central finite differences to `8.23e-11` and Solà Eq. (317) first-order global reset $\mathbf{G}_{\theta\theta}=\mathbf{I}_3+\frac{1}{2}[\delta\hat{\boldsymbol{\theta}}]_\times$ to `2.17e-4` ($\mathcal{O}(\|\delta\hat{\boldsymbol{\theta}}\|^2)$). Full second-order Taylor truncation $\mathbf{I}+\mathbf{F}\Delta t+\frac{1}{2}\mathbf{F}^2\Delta t^2$ plus $\mathbf{G}_{\theta\theta}$ differs from sparse `eskf3d.py` by `0.001 m` in mean RMSE (`0.003 m` mean and `0.034 m` max per-seed absolute difference) under ADR and `0.14 m` in mean RMSE (`0.44 m` mean and `1.79 m` max per-seed absolute difference) under pure INS.

---

## Manuscript Table & Figure to Script & CSV Mapping

| Manuscript Artifact | Generator Script(s) | Output CSV(s) in `results/` |
|---|---|---|
| §3.1 Jacobian & Reset Verification | `scripts/verify_jacobians.py`, `src/run_rev_ablations.py` | `exp_s7_eskf_discretization.csv`, `r1_jacobian_regression_summary.csv` |
| §4.3 Layer-1 Epoch-1 Blocking Audit | `src/run_rev_ablations.py` | `exp_s5_layer1_blocking.csv` |
| Table 4 & Fig. 3 (Exp 1: 30-Seed Main MC & Benign) | `src/run_sim_benchmarks.py`, `src/run_rev_ablations.py`, `src/make_figures.py` | `exp1_benign_only.csv`, `exp1_main_mc.csv`, `exp1_stats.csv`, `exp1_s4_fp_mckf_eqfpr.csv`, `exp_s8_benign_mitigation_audit.csv` |
| Table 5 & Fig. 2 (Exp 2: Pure-INS vs. ADR & IMU Grades) | `src/run_sim_benchmarks.py`, `src/make_figures.py` | `exp2_pure_ins_ablation.csv`, `exp2_trace_pure_ind.csv`, `exp2_trace_adr_mems.csv` |
| Table 6 & Fig. 4 (Exp 3: Zero-Shot Smooth Ramps) | `src/run_sim_benchmarks.py`, `src/run_rev_ablations.py`, `src/make_figures.py` | `exp3_ramp_pulloff.csv`, `exp3_s4_fp_mckf_eqfpr.csv` |
| Fig. 5 (Exps 4 & 5: Angle & Steady Wind Stress) | `src/run_sim_benchmarks.py`, `src/make_figures.py` | `exp4_angle_ablation.csv`, `exp5_wind_stress.csv` |
| Fig. 6 (Exp 6: Recovery Trace & Hyperparameter Plateau) | `src/run_sim_benchmarks.py`, `src/make_figures.py` | `exp6_sensitivity.csv`, `exp2_trace_adr_mems.csv` |
| Tables 8–9 & Fig. 7 (Exp 7: Real Pixhawk 6X + `Raw-Mag-AHRS` + Cluster Stats) | `src/run_real_pixhawk.py`, `src/run_rev_ablations.py`, `src/make_figures.py` | `exp7_real_benign.csv`, `exp7_real_pixhawk.csv`, `exp7_real_showcase_lap080.csv`, `exp7_s4_fp_mckf.csv`, `exp7_real_raw_mag_benign.csv`, `exp7_real_raw_mag_ablation.csv`, `exp7_flight_cluster_stats.csv` |
| Table 10 (Exp 8: Desktop Runtime & Traced Memory) | `src/run_rev_ablations.py`, `src/run_sim_benchmarks.py` | `exp8_runtime_detailed.csv`, `exp8_runtime.csv` |
| Tables 11–12 & Fig. 8 (Exps 9A–9C: Classifiers, Wind Shear, Online Pitot) | `src/run_mcckf_and_exp9.py`, `src/make_figures.py` | `exp9a_classifiers.csv`, `exp9b_wind_shear.csv`, `exp9c_online_pitot.csv` |
| Table 13 & Fig. 9 (Exps 10A–10C: RKF Sweep, Two-Wave/3D, Layer-3 Pareto) | `src/run_exp10_robustness.py`, `src/make_fig9_and_ga.py` | `exp10a_rkf_sweep.csv`, `exp10b_multiwave.csv`, `exp10b_multiwave_trace.csv`, `exp10b_3d_spoof.csv`, `exp10c_reacq_pareto.csv` |

---

## Repository Structure

```text
.
├── src/
│   ├── trajectory3d.py          # 3D fixed-wing UAV kinematics, banked turns, OU wind field
│   ├── sensors3d.py             # 3 IMU grades, GNSS/baro/mag/Pitot sensors, step & ramp spoofers
│   ├── eskf3d.py                # 15-state quaternion ESKF, Joseph updates, ADR, mitigation strategies
│   ├── detector3d.py            # Shadow ESKF, suspicion-frozen wind estimator, 15 features, RF-EMA
│   ├── real_idf_loader.py       # Offline replay adapter for Pixhawk 6X / PX4 flight logs (IDF_DS)
│   ├── run_sim_benchmarks.py    # Reproduces Experiments 1–6 & 8 -> results/
│   ├── run_real_pixhawk.py      # Reproduces Experiment 7 (16 real Pixhawk 6X laps) -> results/
│   ├── run_mcckf_and_exp9.py    # Reproduces CW-ESKF + Experiments 9A–9C -> results/
│   ├── run_exp10_robustness.py  # Reproduces Experiments 10A–10C -> results/
│   ├── run_rev_ablations.py     # Reproduces Raw-Mag-AHRS, FP-MCKF, equal-FPR NIS/CUSUM, S2, S5, S7, S8
│   ├── make_figures.py          # Regenerates Figures 1–8 (PNG + vector PDF) -> figures/
│   └── make_fig9_and_ga.py      # Regenerates Figure 9 (PNG + vector PDF) -> figures/
├── scripts/
│   ├── verify_jacobians.py      # Finite-difference unit tests for H_psi and Sola global reset G_theta
│   ├── verify_results.py        # Prints all manuscript tables (Exps 1–10 + revision audits) from results/*.csv
│   └── download_idf_ds.py       # Selective HTTP-Range fetcher for the 16 IDF_DS laps from Zenodo
├── results/                     # Executed benchmark CSVs backing every table & figure in the manuscript
├── figures/                     # 300-DPI PNG & vector PDF figures (fig1..fig9)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify left-multiplicative attitude Jacobians via central finite differences (< 1 second)
python scripts/verify_jacobians.py

# 3. Verify all manuscript tables directly from the committed CSV results (~1 second)
python scripts/verify_results.py

# 4. Regenerate all 9 publication figures (PNG + vector PDF) from results/ (~12 seconds)
python src/make_figures.py
python src/make_fig9_and_ga.py

# 5. Re-run simulation benchmarks (Exps 1–6, 8, 10)
python src/run_sim_benchmarks.py
python src/run_exp10_robustness.py

# 6. Download the 16 real Pixhawk 6X flight laps from Zenodo and run Exp 7, Exp 9 & revision ablations
python scripts/download_idf_ds.py
python src/run_real_pixhawk.py
python src/run_mcckf_and_exp9.py
python src/run_rev_ablations.py
```

---

## Hardware Dataset Acknowledgment

Experiment 7 and the EKF2-free online raw-magnetometer heading ablation use real autonomous outdoor fixed-wing UAV telemetry logs from the **IDF\_DS Fixed-Wing UAS Telemetry Benchmark** (César García Gascón, Universitat Politècnica de València, 2025, DOI: [`10.5281/zenodo.16992976`](https://doi.org/10.5281/zenodo.16992976)). Only the 16 laps with clean continuous local-frame alignment are used, strictly partitioned into 8 training laps (`lap_001`–`004`, `020`–`021`, `040`–`041`) and 8 unseen test laps (`lap_050`–`051`, `060`–`061`, `070`–`071`, `080`–`081`).

---

## Citation

```bibtex
@misc{zhu2026mitigating,
  author       = {Zhu, Zechuan},
  title        = {Mitigating Delay-Window Contamination and Post-Attack Recovery Stall in Fixed-Wing UAV 3D INS/GNSS Under Gradual Spoofing},
  year         = {2026},
  version      = {v2.0-aerospace-systems},
  howpublished = {Frozen companion codebase and benchmark archive prepared for submission to Aerospace Systems (Springer Nature)},
  url          = {https://github.com/ZZC-CR7/uav-eskf-gnss-spoofing-mitigation}
}
```
