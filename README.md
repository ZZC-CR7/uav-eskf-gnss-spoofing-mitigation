# Air-Data-Assisted Soft-Gated 15-State 3D ESKF for Fixed-Wing UAV GNSS Spoofing Mitigation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Dataset: IDF_DS](https://img.shields.io/badge/Hardware%20Dataset-Zenodo%2016992976-0B5394.svg)](https://doi.org/10.5281/zenodo.16992976)

Reproducible codebase, executed benchmark CSVs, ablation audits, and vector figure generation pipeline accompanying the manuscript prepared for *Aerospace Systems* (Springer Nature):

> **Mitigating Delay-Window Contamination and Post-Attack Recovery Stall in Fixed-Wing UAV 3D INS/GNSS Under Gradual Spoofing**
> **Author:** Zechuan Zhu, Nanjing University of Science and Technology ([ORCID: 0009-0003-0697-7795](https://orcid.org/0009-0003-0697-7795))
> **Contact:** `925101760350@njust.edu.cn`

---

## Architecture Overview

![Decoupled Air-Data-Assisted Soft-Gated 15-State 3D ESKF](figures/fig1_architecture.png)

This repository analyzes and mitigates three coupled failure modes in loosely coupled 3D strapdown INS/GNSS navigation under covert gradual GNSS pull-off spoofing (0.5–3.0 m/s steps and 0.02–0.10 m/s² smooth ramps):

1. **Delay-Window State Contamination (Proposition 1):** Unmitigated velocity updates accepted during finite detection latency corrupt $(\mathbf{v}, \mathbf{b}_a, \delta\boldsymbol{\theta})$ via gravity–tilt cross-covariances, driving pure-INS coasting errors up to **47.2% worse than unprotected tracking** on consumer MEMS IMUs (`306.13 m` vs. `207.94 m`).
2. **Cubic MEMS Coasting Barrier:** Even with zero onset contamination, unaided consumer MEMS dead reckoning accumulates `142.83 m` RMSE over 180 s due to $\frac{1}{6} g \delta b_g t^3$ gyro-bias tilt drift.
3. **Post-Attack Gain Suppression and Recovery Stall (Proposition 2):** Classic robust M-estimation and correntropy Kalman filters (Huber, IGG-III, single-step `CW-ESKF`, and Chen et al. 2017 iterative `FP-MCKF`) follow slow pull-offs and suppress position gain when authentic GNSS returns, stalling across the 60 s post-attack window at **314.94–446.66 m** in simulation (0% recovery across all tested tunings) and **166.34–727.19 m** on real Pixhawk 6X logs.

---

## Summary of Verified Results (Exps 1–10 + Revision Ablations)

| Benchmark | Unprotected (`none`) | Huber RKF | IGG-III RKF | `CW-ESKF` / `FP-MCKF` | 1-Sided CUSUM | **Proposed (`soft_vg_re`)** | Known-Mask Ref. (`KM-Ref`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sim Benign-Only** (30 flights, FPR / RMSE) | — / 0.68 m | — | — | — | — | **0.254% / 0.85 m** (27/30 FA-free) | — |
| **Sim Step 2.0 m/s** (30 seeds, Atk / Post@360) | 207.92 / 32.74 m | 207.72 / 330.96 m | 185.44 / 314.94 m | 207.51 / 371.61 m (`FP`: 192.51 / 446.66 m) | 35.85 / 84.19 m | **35.78 / 10.99 m** (med **0.71 m**, 28/30 rec.) | 35.85 / 0.64 m |
| **Sim Zero-Shot Ramp 0.05 m/s²** (20 seeds) | 174.27 / 29.00 m | 174.27 / 291.60 m | 174.27 / 305.94 m | 174.27 / 332.12 m (`FP`: 174.27 / 432.60 m) | 174.27 / 349.77 m | **43.20 / 7.59 m** (-75.2%) | 34.90 / 0.66 m |
| **Sim Zero-Shot Ramp 0.10 m/s²** (20 seeds) | 190.83 / 30.82 m | 190.84 / 311.48 m | 190.53 / 326.15 m | 190.83 / 352.14 m (`FP`: 190.82 / 450.18 m) | 171.64 / 331.89 m | **36.64 / 7.75 m** (-80.8%) | 34.91 / 0.66 m |
| **Sim Two-Wave 540 s** (20 seeds, two 120 s waves) | 138.7 / 138.6 m | 0% dual rec. | 0% dual rec. | 0% dual rec. | 0% dual rec. | **23.99 / 26.09 m** (**95.0%** dual rec.) | 22.81 / 26.20 m |
| **Real Pixhawk 6X Step 2.0 m/s** (8 unseen laps, `PX4-Clean`) | 138.99 / 2.18 m | 139.01 / 93.25 m | 177.39 / 276.21 m | 139.03 / 243.58 m (`FP`: 229.36 / 548.08 m) | 51.15 / 112.27 m | **79.10 / 36.17 m** (-43.1%, lap $p=0.0011$) | 47.61 / 2.28 m |
| **Real Pixhawk 6X Step 3.0 m/s** (8 unseen laps, `PX4-Clean`) | 208.33 / 2.16 m | 208.38 / 166.34 m | 260.06 / 416.03 m | 208.40 / 370.49 m (`FP`: 292.24 / 727.19 m) | 51.59 / 112.76 m | **52.76 / 25.33 m** (-74.7%, lap $p=7.2\times 10^{-6}$) | 47.61 / 2.28 m |
| **Real Pixhawk 6X Step 3.0 m/s** (`Raw-Mag-AHRS`, GNSS-free) | 208.40 / 2.38 m | 208.62 / 175.54 m | 342.66 / 483.46 m | 208.78 / 372.55 m (`FP`: 346.32 / 929.32 m) | 51.31 / 130.29 m | **71.29 / 60.70 m** (-65.8%, lap $p=0.00011$) | 45.16 / 2.45 m |

*Operational boundaries explicitly disclosed in the manuscript:*
- **Benign non-stationary physical wind shear (Exp 9B):** Sustained 2.0–3.0 m/s frontal shifts induce 84.2%–90.4% FPR and `144.57–230.40 m` RMSE vs. `0.70 m` unprotected.
- **Desktop Python overhead (Exp 8, AMD Ryzen 9 9955HX, Python 3.12.14):** `12.36 ms/s` with 300 trees (`6.83 ms/s` with 50 depth-8 trees), `1.89 MB` peak traced memory.
- **ESKF discretization regression check:** Exact full 2nd-order $\boldsymbol{\Phi}$ + Solà reset Jacobian $\mathbf{G}$ matches sparse `eskf3d.py` within `0.009 m` under ADR and `0.18 m` (`<0.15%`) under pure INS.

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
│   ├── run_exp10_stress.py      # Reproduces Experiments 10A–10C -> results/
│   ├── run_rev_ablations.py     # Reproduces GNSS-free raw-mag AHRS, FP-MCKF, equal-FPR NIS/CUSUM, S7, S2 cluster stats
│   ├── make_figures.py          # Regenerates Figures 1–8 (PNG + vector PDF) -> figures/
│   └── make_fig9_and_ga.py      # Regenerates Figure 9 (PNG + vector PDF) -> figures/
├── scripts/
│   ├── verify_results.py        # Prints all manuscript tables (Exps 1–10 + revision ablations) from results/*.csv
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

# 2. Verify all manuscript tables directly from the committed CSV results (~1 second)
python scripts/verify_results.py

# 3. Regenerate all 9 publication figures (PNG + vector PDF) from results/ (~12 seconds)
python src/make_figures.py
python src/make_fig9_and_ga.py

# 4. Re-run simulation benchmarks (Exps 1–6, 8, 9, 10)
python src/run_sim_benchmarks.py
python src/run_exp10_stress.py

# 5. Download the 16 real Pixhawk 6X flight laps from Zenodo and run Exp 7, Exp 9 & revision ablations
python scripts/download_idf_ds.py
python src/run_real_pixhawk.py
python src/run_mcckf_and_exp9.py
python src/run_rev_ablations.py
```

---

## Hardware Dataset Acknowledgment

Experiment 7 and the raw-magnetometer heading ablation use real autonomous outdoor fixed-wing UAV telemetry logs from the **IDF\_DS Fixed-Wing UAS Telemetry Benchmark** (César García Gascón, Universitat Politècnica de València, 2025, DOI: [`10.5281/zenodo.16992976`](https://doi.org/10.5281/zenodo.16992976)). Only the 16 laps with clean continuous local-frame alignment are used, strictly partitioned into 8 training laps (`lap_001`–`004`, `020`–`021`, `040`–`041`) and 8 unseen test laps (`lap_050`–`051`, `060`–`061`, `070`–`071`, `080`–`081`).

---

## Citation

```bibtex
@misc{zhu2026mitigating,
  author       = {Zhu, Zechuan},
  title        = {Mitigating Delay-Window Contamination and Post-Attack Recovery Stall in Fixed-Wing UAV 3D INS/GNSS Under Gradual Spoofing},
  year         = {2026},
  howpublished = {Pre-submission codebase and benchmark archive prepared for Aerospace Systems (Springer Nature)},
  url          = {https://github.com/ZZC-CR7/uav-eskf-gnss-spoofing-mitigation}
}
```
