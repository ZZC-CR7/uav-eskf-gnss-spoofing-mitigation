# Air-Data-Assisted Soft-Gated 15-State 3D ESKF for Fixed-Wing UAV GNSS Spoofing Mitigation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Dataset: IDF_DS](https://img.shields.io/badge/Hardware%20Dataset-Zenodo%2016992976-0B5394.svg)](https://doi.org/10.5281/zenodo.16992976)

Official reproducible codebase, executed benchmark CSVs, and figure generation pipeline for the *Measurement* (Elsevier) manuscript:

> **Mitigating Delay-Window State Contamination and Post-Attack Lock-Out in Fixed-Wing UAV 3D INS/GNSS Navigation Under Gradual GNSS Spoofing**
> **Author:** Zechuan Zhu, Nanjing University of Science and Technology ([ORCID: 0009-0003-0697-7795](https://orcid.org/0009-0003-0697-7795))
> **Contact:** `925101760350@njust.edu.cn`

---

## Architecture Overview

![Decoupled Air-Data-Assisted Soft-Gated 15-State 3D ESKF](figures/fig1_architecture.png)

This repository investigates and mitigates three coupled failure modes in loosely coupled 3D strapdown INS/GNSS navigation under covert gradual GNSS pull-off spoofing (0.5–3.0 m/s steps and 0.02–0.10 m/s² smooth ramps):

1. **Delay-Window State Contamination:** Velocity updates accepted during finite detection latency corrupt $(\mathbf{v}, \mathbf{b}_a, \delta\boldsymbol{\theta})$ via gravity–tilt cross-covariances, causing pure-INS coasting errors up to **47.2% worse than unprotected tracking** on consumer MEMS IMUs (`306.13 m` vs. `207.94 m`).
2. **Cubic MEMS Coasting Barrier:** Even with zero onset contamination, unaided consumer MEMS dead reckoning accumulates `142.83 m` RMSE over 180 s due to $\frac{1}{6} g \delta b_g t^3$ gyro-bias tilt drift.
3. **Post-Attack Lock-Out Trap:** Classic robust M-estimation Kalman filters (Huber, IGG-III) silently follow slow pull-offs and then reject restored authentic GNSS signals as extreme outliers, remaining trapped at **314.94–371.61 m** (Huber, IGG-III, and MCCKF) in simulation and **166.34–416.03 m** on real Pixhawk 6X hardware.

---

## Summary of Key Verified Results

| Benchmark | Unprotected (`none`) | Huber RKF | IGG-III RKF | CUSUM Gate | Hard + VG | **Proposed (`soft_vg_re`)** | Oracle Bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sim Benign-Only** (30 flights, FPR / RMSE) | — / 0.68 m | — | — | — | — | **0.254% / 0.85 m** (27/30 FA-free) | — |
| **Sim Step 2.0 m/s** (30 seeds, Atk / Post@360; MCCKF: 207.51 / 371.61 m) | 207.92 / 32.74 m | 207.72 / 330.96 m | 185.44 / 314.94 m | 35.85 / 84.19 m | 46.07 / 0.80 m | **35.78 / 10.99 m** (-82.8%) | 35.85 / 0.64 m |
| **Sim Zero-Shot Ramp 0.05 m/s²** (20 seeds) | 174.27 / 29.00 m | 174.27 / 291.60 m | 174.27 / 305.94 m | 174.27 / 349.77 m | 59.56 / 0.76 m | **43.20 / 7.59 m** (-75.2%) | 34.90 / 0.66 m |
| **Sim Zero-Shot Ramp 0.10 m/s²** (20 seeds) | 190.83 / 30.82 m | 190.84 / 311.48 m | 190.53 / 326.15 m | 171.64 / 331.89 m | 48.47 / 0.77 m | **36.64 / 7.75 m** (-80.8%) | 34.91 / 0.66 m |
| **Real Pixhawk 6X Step 2.0 m/s** (24 trials) | 138.99 / 2.18 m | 139.01 / 93.25 m | 177.39 / 276.21 m | 51.15 / 112.27 m | 135.35 / 9.09 m | **79.10 / 36.17 m** (-43.1%) | 47.61 / 2.28 m |
| **Real Pixhawk 6X Step 3.0 m/s** (24 trials) | 208.33 / 2.16 m | 208.38 / 166.34 m | 260.06 / 416.03 m | 51.59 / 112.76 m | 136.86 / 7.84 m | **52.76 / 25.33 m** (-74.7%) | 47.61 / 2.28 m |
| **Real Pixhawk 6X Ramp 0.05 m/s²** (24 trials) | 105.87 / 2.20 m | 105.84 / 65.49 m | 117.73 / 206.76 m | 73.16 / 139.46 m | 102.84 / 7.78 m | **86.21 / 34.74 m** (-18.6%, $p=0.0007$) | 47.61 / 2.28 m |

*Total single-core Python runtime (protected ESKF + shadow ESKF + RF): **< 13 ms/s** (300-tree default) or **7.0 ms/s** (50-tree embedded `RF_50_d8`). Exp 9 additionally benchmarks 5 ML classifier backbones (`LogReg`, `MLP`, `HistGB`, `RF_50_d8`, `RF_300_d12`), benign physical wind shear (0–3 m/s), and zero-prior online causal Pitot self-calibration on real Pixhawk 6X flights.*

---

## Repository Structure

```text
.
├── src/
│   ├── trajectory3d.py        # 3D fixed-wing UAV kinematics, banked turns, OU wind field
│   ├── sensors3d.py           # 3 IMU grades, GNSS/baro/mag/Pitot sensors, step & ramp spoofers
│   ├── eskf3d.py              # 15-state quaternion ESKF, Joseph updates, ADR, all 10 strategies
│   ├── detector3d.py          # Shadow ESKF, suspicion-frozen wind estimator, 15 features, RF-EMA
│   ├── real_idf_loader.py     # Adapter for real Holybro Pixhawk 6X / PX4 flights (IDF_DS)
│   ├── run_sim_benchmarks.py  # Reproduces Experiments 1–6 & 8 -> results/
│   ├── run_real_pixhawk.py    # Reproduces Experiment 7 (16 real Pixhawk 6X laps) -> results/
│   └── make_figures.py        # Regenerates all 8 publication figures -> figures/
├── scripts/
│   ├── verify_results.py      # Prints Tables 3–6 directly from results/*.csv (1 s)
│   └── download_idf_ds.py     # Selective HTTP-Range fetcher for the 16 IDF_DS laps from Zenodo
├── results/                   # Executed benchmark CSVs backing every table & plot in the paper
├── figures/                   # 300-DPI PNG & vector PDF figures (fig1..fig8)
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

# 3. Regenerate all 8 publication figures (PNG + vector PDF) from results/ (~10 seconds)
python src/make_figures.py

# 4. Re-run all 3D Monte Carlo simulation benchmarks (Exps 1–6 & 8; multi-core)
python src/run_sim_benchmarks.py

# 5. Download the 16 real Pixhawk 6X flight laps from Zenodo and run Experiment 7
python scripts/download_idf_ds.py
python src/run_real_pixhawk.py
```

---

## Hardware Dataset Acknowledgment

Experiment 7 uses real autonomous outdoor fixed-wing UAV telemetry logs from the **IDF\_DS Fixed-Wing UAS Telemetry Benchmark** (César García Gascón, Universitat Politècnica de València, 2025, DOI: [`10.5281/zenodo.16992976`](https://doi.org/10.5281/zenodo.16992976)). Only the 16 laps with clean continuous local-frame alignment are used, strictly partitioned into 8 training laps (`lap_001`–`004`, `020`–`021`, `040`–`041`) and 8 unseen test laps (`lap_050`–`051`, `060`–`061`, `070`–`071`, `080`–`081`).

---

## Citation

```bibtex
@article{zhu2026mitigating,
  author  = {Zhu, Zechuan},
  title   = {Mitigating Delay-Window State Contamination and Post-Attack Lock-Out in Fixed-Wing UAV 3D INS/GNSS Navigation Under Gradual GNSS Spoofing},
  journal = {Measurement},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```
