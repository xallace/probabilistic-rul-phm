# Probabilistic RUL & Telemetry PHM (`Stage 1`)

**Probabilistic Remaining Useful Life (RUL) survival forecasting from multi-sensor telemetry under shifting operating regimes and right-censored fleet histories.**

[![Benchmark](https://img.shields.io/badge/Benchmark-NASA%20C--MAPSS%20FD004-56a8e4?style=flat-square)](#3-verified-nasa-c-mapss-fd004-ablation)
[![NASA PHM Score](https://img.shields.io/badge/NASA%20PHM%20Score-1132.1%20(%E2%88%9271.0%25)-58b691?style=flat-square)](#3-verified-nasa-c-mapss-fd004-ablation)
[![Median RMSE](https://img.shields.io/badge/Median%20RUL%20RMSE-13.96%20cycles%20(%E2%88%9234.1%25)-58b691?style=flat-square)](#3-verified-nasa-c-mapss-fd004-ablation)
[![License: MIT](https://img.shields.io/badge/License-MIT-a8b3c5?style=flat-square)](LICENSE)

---

## 1. Engineering Problem Statement

In industrial prognostics and health management (PHM) — across automotive powertrains, rotating machinery, and wind-turbine drivetrains — deterministic point RUL regressors ($\hat{y}_t$) fail in two ways that directly impact field reliability and warranty budgets:

1. **No uncertainty or asymmetric risk quantification:** Predicting 45 cycles when actual failure occurs at 15 cycles (late prediction) causes unscheduled roadside/plant downtime, whereas an early warning merely brings forward a planned service slot.
2. **Right-censored fleet data & regime shifts:** Most real-world assets are still running or retired before failure ($e_i = 0$, right-censored), while multi-channel sensor readings jump dramatically across operating points (speed, load, altitude, ambient conditions) — masking subtle mechanical degradation.

Rather than outputting a single scalar, this pipeline predicts a calibrated **timepoint survival distribution**:

$$S(\tau \mid x_{1:t}) = P(\text{RUL}_t > \tau \mid x_{1:t}), \qquad F(\tau \mid x_{1:t}) = 1 - S(\tau \mid x_{1:t}) = P(\text{RUL}_t \le \tau \mid x_{1:t})$$

giving reliability engineers full RUL quantiles (`P5`, `P25`, `P50`, `P75`, `P95`) and calibrated failure probabilities within any operational maintenance horizon $H$.

---

## 2. Architecture & Methodology

```text
Multi-Sensor Telemetry (21 active channels + 3 operating settings)
   │
   ├─► KMeans Operating-Regime Clustering (k=6, fitted strictly on train units)
   │      └─► Per-regime StandardScaler → removes operating-point confounding
   ├─► Cumulative Wear Proxies (cum_cycles = cycle/300, cum_energy = Σ||x̃||²/300)
   │      └─► Captures irreversible degradation state beyond the 30-cycle window
   │
   ▼ Sliding Window (T = 30 cycles, F = 23 features)
5-Model Deep Ensemble (ConvGRUSurvivalNet, independent seeds)
   ├─► Conv1d Block 1 (23→64, k=3, pad=1, BatchNorm1d, GELU, Dropout 0.2)
   ├─► Conv1d Block 2 (64→64, k=3, pad=1, BatchNorm1d, GELU — no conv dropout)
   ├─► 2-Layer GRU (hidden_dim=64, inter-layer dropout=0.2)
   └─► LayerNorm → Linear(64→32) → GELU → Dropout(0.2) → Linear(32→2)
         Head bias [4.0, 0.0] initializes α ≈ 61.3 cycles, β = 4.3:
           α = 15 · softplus(z_α) + 1.0   (scale, cycles)
           β = 0.6 + 7.4 · sigmoid(z_β)   (shape; β > 1 encodes wear-out aging)
   │
   ▼ Mixture Survival Curve (closed-form analytic S_ens(H) at horizon H = 30c)
S_ens(τ | x_{1:t}) = (1/5) · Σ_{m=1}^{5} exp( -(τ / α_m)^{β_m} )
```

### Key Modeling & Validation Decisions

- **Continuous-Time Right-Censored Weibull NLL (WTTE-style):** Every training window $(x, y, e)$ contributes exact failure density when $e = 1$ (observed failure) and survival probability $S(y) = \exp(-(y/\alpha)^\beta)$ when $e = 0$ (right-censored):
  $$\mathcal{L}_{\text{NLL}}(\alpha, \beta; y, e) = -\left[ e \cdot \left(\ln\frac{\beta}{\alpha} + (\beta - 1)\ln\frac{y}{\alpha}\right) - \left(\frac{y}{\alpha}\right)^{\beta} \right]$$
- **Strict Asset-Level Splitting (Zero Data Leakage):** 249 training engines are split 80/20 at the engine-ID level (`200` train / `49` validation units). Operating-regime `StandardScaler`, `KMeans(k=6)`, and per-cluster sensor scalers are fitted strictly on training units only.
- **Simulated Fleet Right-Censoring (`25%`):** During training, 25% of training engines (`51/200`) are randomly truncated prior to failure (`event = 0`), forcing the model to learn from partial fleet trajectories without discarding healthy assets.
- **Deep Ensemble Uncertainty (`M = 5`):** Averaging survival functions across 5 independently seeded `ConvGRUSurvivalNet` members captures both aleatoric wear scatter (within each Weibull head) and epistemic uncertainty (across ensemble members).

---

## 3. Verified NASA C-MAPSS `FD004` Ablation

**Benchmark & Evaluation Protocol (explicitly scoped):**
- **Dataset:** NASA C-MAPSS **`FD004`** — the hardest multi-regime, multi-fault subset (**249 training engines** / 61,249 cycles; **248 held-out test engines** / 41,214 cycles, official uncapped test RUL range `[6, 195]` cycles; **6 operating conditions**; **2 fault modes**: HPC & Fan degradation).
- **Target Convention:** Standard **piecewise-linear RUL capped at 130 cycles** during training. Because capping test ground truth at `130` cycles vs. evaluating against uncapped official test RUL (`[6, 195]` cycles) materially changes point error and coverage on healthy engines, **both** evaluation views are reported below.
- **Ablation Variable:** Identical 5-model Conv-GRU Weibull ensemble, identical asset split, identical 25% right-censoring, and identical seed (`42`) — changing **only** `n_op_clusters` from `k = 1` (global z-score scaling) to `k = 6` (operating-regime-conditioned z-score scaling).

### 3.1 Capped (`<= 130c`) vs. Uncapped Official Test RUL (`k=6`, v2)

| Metric (Final Cycle, 248 Test Engines) | Capped Test RUL (`<= 130c`) | Uncapped Official Test RUL |
| :--- | :---: | :---: |
| **Median RUL RMSE** | **`13.96` cycles** | `24.93` cycles |
| **Median RUL MAE** | **`9.74` cycles** | `17.17` cycles |
| **NASA Asymmetric PHM Score** | **`1132.1`** | `3836.4` |
| **Concordance Index (C-index)** | **`0.9059`** | `0.8872` |
| **90% Interval Coverage (`P5–P95`)** | **`96.4%`** | `78.2%` |
| **Mean / Median 90% Interval Width** | **`53.63` / `59.14` cycles** | `53.63` / `59.14` cycles |
| **Brier Score @ 30 cycles (exact analytic)** | **`0.0264`** | **`0.0264`** |

> **Why capped vs. uncapped metrics diverge:** Training targets are capped at `130` cycles, so the model saturates near `~125–130` cycles for healthy engines whose official test RUL extends up to `195` cycles. This structural cap accounts for the RMSE/PHM gap and lower uncapped coverage (`78.2%`), while **near-failure decision risk (`Brier @ 30c = 0.0264`) is strictly invariant** to the 130-cycle cap.

### 3.2 Controlled Operating-Regime Ablation (`k=1` vs. `k=6`, Capped `<= 130c`)

| Metric | Global Scaling `k=1` (Run 1) | Global Scaling `k=1` (Standalone Replicate) | Regime-Aware `k=6` (v2) | Improvement (`k=6` vs. `k=1` Run 1 / Replicate) |
| :--- | :---: | :---: | :---: | :---: |
| **Median RUL RMSE (final cycle)** | `21.18` c | `21.27` c | **`13.96` c** | **`−34.1%`** / **`−34.4%`** |
| **Median RUL MAE (final cycle)** | `15.60` c | `15.90` c | **`9.74` c** | **`−37.6%`** / **`−38.7%`** |
| **NASA Asymmetric PHM Score** | `3903.1` | `3915.1` | **`1132.1`** | **`−71.0%`** / **`−71.1%`** |
| **Concordance Index (C-index)** | `0.8479` | `0.8468` | **`0.9059`** | **`+0.0580`** / **`+0.0591`** |
| **90% Interval Coverage (`P5–P95`)** | `90.3%` | `91.5%` | **`96.4%`** *(width `53.63` c)* | `+6.1 pp` / `+4.9 pp` |
| **Brier Score @ 30c (final cycle)** | `0.0537` | `0.0548` | **`0.0264`** | **`−50.8%`** / **`−51.8%`** |
| **Val / Test Brier @ 30c (all windows)** | `0.0325 / 0.0126` | `0.0342 / 0.0127` | **`0.0198 / 0.0075`** | `−39.1% / −40.5%` *(vs. Run 1)* |
| **Val / Test ECE @ 30c (all windows)** | `0.0262 / 0.0018` | `0.0325 / 0.0039` | `0.0145 / 0.0054` | `k=1` slightly lower Test ECE; `k=6` halves Brier |

> **Run-to-run spread & calibration trade-off (provenance-audited):**
> - Comparing the `k=1` **standalone replicate** (`notebooks/FD004_ablation_k1.ipynb`) against `k=1` Run 1 shows `< 0.5%` relative spread on **RMSE (`0.42%`)**, **NASA PHM Score (`0.31%`)**, and **C-index (`0.13%`)**, whereas **MAE (`1.92%`)**, **Brier@30c (`2.05%`)**, and small-magnitude **ECE** (`Val 0.0262 vs. 0.0325`, `Test 0.0018 vs. 0.0039`) vary more across CUDA runs.
> - On all test windows, `k=1` attained slightly lower overall **Test ECE** (`0.0018` primary / `0.0039` standalone replicate vs. `0.0054` for `k=6`), while `k=6` cut final-cycle **Brier@30c by ~51%** (`0.0537 / 0.0548 → 0.0264`) and all-window test Brier by **~41%** (`0.0126 / 0.0127 → 0.0075`), demonstrating substantially sharper risk resolution near failure.
> - Raw v2 outputs and provenance-audited summaries live in [`results/metrics_FD004_k6.json`](results/metrics_FD004_k6.json), [`results/ablation_FD004_k1_vs_k6_v2.md`](results/ablation_FD004_k1_vs_k6_v2.md), [`results/ablation_FD004_verified.json`](results/ablation_FD004_verified.json), and [`results/ablation_FD004_verified.md`](results/ablation_FD004_verified.md).

### Diagnostic & Calibration Visuals

![NASA C-MAPSS FD004 k=1 vs k=6 Ablation Summary](results/ablation_FD004_k1_vs_k6_chart.png)

*Figure 1 — Quantitative impact of KMeans operating-regime normalization (`k=6`, v2) vs. global standardization (`k=1`, Run 1) on held-out `FD004` engines (`<= 130c` capped test RUL). Removing operating-point variance cuts the asymmetric NASA PHM score by 71.0% and halves the 30-cycle Brier score.*

![FD004 k=6 Three-Panel Diagnostics](results/diagnostics_FD004_k6.png)

*Figure 2 — Regime-aware (`k=6`, v2) diagnostics on held-out `FD004`: (left) all 248 test engines sorted by true capped RUL with predicted median and 90% prediction interval (`96.4%` empirical coverage, `53.63`-cycle mean width); (center) equal-count reliability diagram (`Val ECE=0.0145, Brier=0.0198`; `Test ECE=0.0054, Brier=0.0075`); (right) Unit #1 mixture survival curve $S(\tau)$ with decision threshold $1 - p^* = 0.90$ (`P_fail@30c = 0.65`, true RUL = 22c).*

| Regime-Aware `k=6` (v2) Calibration | Global `k=1` (Standalone Replicate) Calibration |
| :---: | :---: |
| ![k=6 v2 Calibration](results/calibration_quantile_FD004_k6.png) | ![k=1 Replicate Calibration](results/calibration_quantile_FD004_k1.png) |

<details>
<summary>Additional Provenance Artifact: Global <code>k=1</code> Run 1 Calibration Curve (<code>RMSE 21.18</code>, <code>Brier 0.0537</code>)</summary>

![k=1 Run 1 Calibration](results/calibration_quantile_FD004_k1_run1.png)

</details>

---

## 4. From Calibrated Survival Risk to Maintenance & Warranty Decisions

Why does **probability quality** (`Brier @ 30c = 0.0264`, exact analytic $S_{\text{ens}}(30.0)$) matter as much as RMSE in production reliability engineering?

Suppose a planned preventive intervention costs $C_{\text{PM}}$, whereas an unscheduled in-service failure or warranty breakdown within the next $H = 30$ cycles incurs total unplanned cost $C_{\text{unplanned}} > C_{\text{PM}}$ (replacement part + towing, secondary damage, SLA/warranty penalty, downtime). Under expected-cost minimization, preventive replacement is triggered whenever the predicted horizon failure probability exceeds the cost-ratio threshold:

$$P(\text{RUL}_t \le H \mid x_{1:t}) = 1 - S_{\text{ens}}(H \mid x_{1:t}) \;\ge\; p^* = \frac{C_{\text{PM}}}{C_{\text{unplanned}}}$$

- **Concrete policy evaluation (`metrics_FD004_k6.json`):** With $C_{\text{PM}} = \text{€}1{,}500$ and $C_{\text{unplanned}} = \text{€}15{,}000$, the optimal action threshold is $p^* = \frac{1500}{15000} = 0.10$ (equivalently $S_{\text{ens}}(30) \le 0.90$, plotted as the horizontal line in Figure 2, right). On the 248 held-out `FD004` test engines at their final inspection cycle, this policy flags **`80 / 248` engines** for proactive service.
- A **point regressor** cannot evaluate $p^* = 0.10$ consistently across varying uncertainty regimes.
- A **calibrated survival ensemble** maps directly to fleet triage tiers (`Green: P < 0.05`, `Amber / Plan Slot: 0.05 ≤ P < p*`, `Red / Pull Asset: P ≥ p*`) and enables direct expected warranty-reserve forecasting across an active fleet.

---

## 5. Position in the Engineering Digital Thread

This repository forms **Stage 4** of a connected four-stage durability & prognostics showcase on [`xallace.github.io`](https://xallace.github.io/#digital-thread):

1. **Mechanical Design & DFM:** [`topology-dfm-lab`](https://github.com/xallace/topology-dfm-lab) · [`tolerance-stack-lab`](https://github.com/xallace/tolerance-stack-lab) · [`pla100-mbd-studio`](https://github.com/xallace/pla100-mbd-studio)
2. **Operating Load Spectra:** [`vehicle-dynamics-labs`](https://xallace.github.io/vehicle-dynamics-labs/) (10-module Mitschke/Wallentowitz chassis & road-PSD suite)
3. **First-Principles Fatigue Physics (OpenRSI Physics Commons):** [`pc506-316l-fatigue-initiation`](https://github.com/xallace/pc506-316l-fatigue-initiation) (`PC-506`) · [`physics-commons-fcg-olul3`](https://github.com/xallace/physics-commons-fcg-olul3) (`FCG-OLUL-3`) · [`physics-commons-mfx-np15`](https://github.com/xallace/physics-commons-mfx-np15) (`MFX-NP-15`)
4. **Probabilistic RUL & Telemetry ML:** **`probabilistic-rul-phm`** *(this repository)*

---

## 6. Roadmap

- **Stage 2 — Real-World Wind-Turbine SCADA (`CARE to Compare`, Zenodo `10958775`):** Transfer the exact `ConvGRUSurvivalNet` + right-censored Weibull NLL backbone from simulated turbofan telemetry to noisy, real-world multi-farm wind-turbine SCADA streams with strict temporal & turbine-ID splits, missing-sensor masking, and seasonal/ambient regime conditioning.
- **Stage 3 — Physics-Coupled Load-Spectrum Prognostics:** Fuse variable-amplitude load spectra generated by [`Vehicle Dynamics Labs`](https://xallace.github.io/vehicle-dynamics-labs/) and sequence-effect crack-growth physics from [`physics-commons-fcg-olul3`](https://github.com/xallace/physics-commons-fcg-olul3) (`FCG-OLUL-3` overload/underload strip-yield retardation) as physics-informed wear features feeding the survival model.

---

## 7. Repository Structure & Reproducibility

```text
probabilistic-rul-phm/
├── notebooks/
│   ├── stage1_probabilistic_rul_FD004_k6_v2.ipynb # Complete 5/5-cell v2 k=6 pipeline, capped+uncapped eval
│   └── FD004_ablation_k1.ipynb                    # Global-scaling (k=1) standalone replicate + provenance note
├── results/
│   ├── metrics_FD004_k6.json                      # Raw v2 k=6 JSON (capped, uncapped, calibration, decision policy)
│   ├── readme_table_FD004_k6.md                   # Raw v2 k=6 markdown metrics table
│   ├── ablation_FD004_k1_vs_k6_v2.md              # Raw provenance-guarded k=1 (replicate) vs k=6 (v2) table
│   ├── ablation_FD004_verified.json               # Provenance-audited JSON covering v2 k=6 + both k=1 runs
│   ├── ablation_FD004_verified.md                 # Provenance-audited markdown report & run-to-run spread
│   ├── ablation_FD004_k1_vs_k6_chart.png          # Verified k=1 vs k=6 (v2) comparison chart
│   ├── diagnostics_FD004_k6.png                   # Raw v2 k=6 3-panel diagnostic plot
│   ├── calibration_quantile_FD004_k6.png          # Raw v2 k=6 equal-count calibration curve
│   ├── calibration_quantile_FD004_k1.png          # Equal-count calibration (k=1 standalone replicate)
│   └── calibration_quantile_FD004_k1_run1.png     # Equal-count calibration (k=1 primary run)
├── requirements.txt
├── LICENSE
└── README.md
```

### Quickstart (Google Colab GPU or Local PyTorch)

```bash
pip install -r requirements.txt
jupyter notebook notebooks/stage1_probabilistic_rul_FD004_k6_v2.ipynb
```

Dataset download uses `kagglehub` (`behrad3d/nasa-cmaps`). On a single NVIDIA T4 GPU (Google Colab), training all 5 ensemble members on `FD004` (`25` epochs each) takes ~3–4 minutes.
