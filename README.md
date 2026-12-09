# Probabilistic RUL & Telemetry PHM (`Stage 1 + Stage 2`)

**Probabilistic Remaining Useful Life (RUL) survival forecasting and unsupervised Normal-Behavior Modeling (NBM) across multi-sensor turbofan telemetry (`NASA C-MAPSS FD004`) and real-world wind-turbine SCADA (`CARE to Compare v6`, 95 events).**

[![Stage 1 Benchmark](https://img.shields.io/badge/Stage%201-NASA%20C--MAPSS%20FD004-56a8e4?style=flat-square)](#3-stage-1-nasa-c-mapss-fd004-ablation)
[![NASA PHM Score](https://img.shields.io/badge/FD004%20PHM%20Score-1132.1%20(%E2%88%9271.0%25)-58b691?style=flat-square)](#3-stage-1-nasa-c-mapss-fd004-ablation)
[![Stage 2 Benchmark](https://img.shields.io/badge/Stage%202-CARE%20Wind%20SCADA%20(95%20Events)-56a8e4?style=flat-square)](#5-stage-2-real-world-wind-turbine-scada-care-to-compare-v6-zenodo-15846963-95-events)
[![Stage 2b NBM](https://img.shields.io/badge/Stage%202b%20NBM%20AUROC-0.90%20%7C%200.65%20%7C%200.79-58b691?style=flat-square)](#52-stage-2b-unsupervised-normal-behavior-models-nbm--zero-fault-labels)
[![License: MIT](https://img.shields.io/badge/License-MIT-a8b3c5?style=flat-square)](LICENSE)

---

## 1. Engineering Problem Statement

In industrial prognostics and health management (PHM) — across automotive powertrains, rotating machinery, and wind-turbine drivetrains — deterministic point RUL regressors ($\hat{y}_t$) fail in two ways that directly impact field reliability and warranty budgets:

1. **No uncertainty or asymmetric risk quantification:** Predicting 45 cycles when actual failure occurs at 15 cycles (late prediction) causes unscheduled roadside/plant downtime, whereas an early warning merely brings forward a planned service slot.
2. **Right-censored fleet data, regime shifts, and sim-to-real boundaries:** Most real-world assets are still running or retired before failure ($e_i = 0$, right-censored), while multi-channel sensor readings jump dramatically across operating points (speed, load, wind speed, ambient conditions). Moreover, when moving from simulated run-to-failure fleets (Stage 1) to sparse, high-dimensional field SCADA with heterogeneous fault modes (Stage 2), end-to-end supervised survival can overfit and must be paired with unsupervised Normal-Behavior Models (NBM).

Rather than outputting a single scalar, Stage 1 predicts a **timepoint survival distribution** calibrated specifically at the operational near-failure horizon ($H = 30$ cycles):

$$S(\tau \mid x_{1:t}) = P(\text{RUL}_t > \tau \mid x_{1:t}), \qquad F(\tau \mid x_{1:t}) = 1 - S(\tau \mid x_{1:t}) = P(\text{RUL}_t \le \tau \mid x_{1:t})$$

giving reliability engineers RUL quantiles (`P5`, `P25`, `P50`, `P75`, `P95`) and near-failure horizon probabilities $P(\text{RUL}_t \le 30\text{c} \mid x_{1:t})$. Stage 2 then stress-tests the exact same survival backbone on 95 real wind-turbine events (`CARE to Compare v6`) and resolves the supervised high-dimensional overfitting boundary with healthy-only PCA & Denoising Autoencoder NBMs.

---

## 2. Stage 1 Architecture & Methodology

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

## 3. Stage 1: NASA C-MAPSS `FD004` Ablation

**Benchmark & Evaluation Protocol (explicitly scoped):**
- **Dataset:** NASA C-MAPSS **`FD004`** — the hardest multi-regime, multi-fault subset (**249 training engines** / 61,249 cycles; **248 held-out test engines** / 41,214 cycles, official uncapped test RUL range `[6, 195]` cycles; **6 operating conditions**; **2 fault modes**: HPC & Fan degradation).
- **Target Convention & Calibration Scope:** Training uses the standard **piecewise-linear RUL cap at 130 cycles**, which caps **`13,201 / 36,816` training windows** (`35.9%`) at `130` cycles. Consequently, **calibration claims apply specifically to the evaluated 30-cycle near-failure horizon `P(RUL <= 30c)`**, whereas the upper survival tail is structurally truncated by the 130-cycle training cap (yielding `78.2%` empirical 90% coverage in the GPU run and `79.8%` in the independent CPU reproduction against official uncapped test labels). Both capped and uncapped test evaluations are reported side-by-side below.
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

> **Why capped vs. uncapped metrics diverge:** Because `13,201 / 36,816` training windows are capped at `130` cycles, the upper survival tail saturates near `~125–130` cycles for healthy engines whose official test RUL extends up to `195` cycles. This structural cap accounts for the RMSE/PHM gap and lower uncapped 90% coverage (`78.2%` GPU / `79.8%` CPU reproduction), while **near-failure horizon risk (`P(RUL <= 30c)`, `Brier @ 30c = 0.0264`) is strictly invariant** to the 130-cycle upper cap.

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

> **Run-to-run spread, calibration trade-off & independent CPU verification (provenance-audited):**
> - Comparing the `k=1` **standalone replicate** (`notebooks/FD004_ablation_k1.ipynb`) against `k=1` Run 1 shows `< 0.5%` relative spread on **RMSE (`0.42%`)**, **NASA PHM Score (`0.31%`)**, and **C-index (`0.13%`)**, whereas **MAE (`1.92%`)**, **Brier@30c (`2.05%`)**, and small-magnitude **ECE** (`Val 0.0262 vs. 0.0325`, `Test 0.0018 vs. 0.0039`) vary more across CUDA runs.
> - On all test windows at the evaluated 30-cycle horizon (`P(RUL <= 30c)`), `k=1` attained slightly lower overall **Test ECE** (`0.0018` primary / `0.0039` standalone replicate vs. `0.0054` for `k=6`), while `k=6` cut final-cycle **Brier@30c by ~51%** (`0.0537 / 0.0548 → 0.0264`) and all-window test Brier by **~41%** (`0.0126 / 0.0127 → 0.0075`), demonstrating substantially sharper risk resolution near failure.
> - **Independent CPU Verification (Commit `1a93534`):** Retraining all 10 models (`5 × k=1` + `5 × k=6`) from scratch on CPU under a unified evaluator independently confirmed the ablation effect: **capped RMSE `−33.5%`**, **capped PHM `−65.6%`**, **official uncapped RMSE `−19.4%`**, **official uncapped PHM `−52.0%`**, **uncapped 90% coverage `79.8%`**, and **unified-evaluator 30-cycle Brier `−51.3%`**.
> - Raw v2 outputs and provenance-audited summaries live in [`results/metrics_FD004_k6.json`](results/metrics_FD004_k6.json), [`results/ablation_FD004_k1_vs_k6_v2.md`](results/ablation_FD004_k1_vs_k6_v2.md), [`results/ablation_FD004_verified.json`](results/ablation_FD004_verified.json), and [`results/ablation_FD004_verified.md`](results/ablation_FD004_verified.md).

### Stage 1 Diagnostic & Calibration Visuals

![NASA C-MAPSS FD004 k=1 vs k=6 Ablation Summary](results/ablation_FD004_k1_vs_k6_chart.png)

*Figure 1 — Quantitative impact of KMeans operating-regime normalization (`k=6`, v2) vs. global standardization (`k=1`, Run 1) on held-out `FD004` engines (`<= 130c` capped test RUL). Removing operating-point variance cuts the asymmetric NASA PHM score by 71.0% and halves the 30-cycle Brier score.*

![FD004 k=6 Three-Panel Diagnostics](results/diagnostics_FD004_k6.png)

*Figure 2 — Regime-aware (`k=6`, v2) diagnostics on held-out `FD004`: (left) all 248 test engines sorted by true capped RUL with predicted median and 90% prediction interval (`96.4%` empirical coverage, `53.63`-cycle mean width); (center) equal-count reliability diagram for `P(RUL <= 30c)` (`Val ECE=0.0145, Brier=0.0198`; `Test ECE=0.0054, Brier=0.0075`); (right) Unit #1 mixture survival curve $S(\tau)$ with decision threshold $1 - p^* = 0.90$ (`P_fail@30c = 0.65`, true RUL = 22c).*

| Regime-Aware `k=6` (v2) Calibration (`P(RUL <= 30c)`) | Global `k=1` (Standalone Replicate) Calibration (`P(RUL <= 30c)`) |
| :---: | :---: |
| ![k=6 v2 Calibration](results/calibration_quantile_FD004_k6.png) | ![k=1 Replicate Calibration](results/calibration_quantile_FD004_k1.png) |

<details>
<summary>Additional Provenance Artifact: Global <code>k=1</code> Run 1 Calibration Curve (<code>RMSE 21.18</code>, <code>Brier 0.0537</code>)</summary>

![k=1 Run 1 Calibration](results/calibration_quantile_FD004_k1_run1.png)

</details>

---

## 4. From Horizon Survival Risk to Maintenance & Warranty Decisions

Why does **near-failure probability quality** (`P(RUL <= 30c)`, `Brier @ 30c = 0.0264`, exact analytic $S_{\text{ens}}(30.0)$) matter as much as RMSE in production reliability engineering?

Suppose a planned preventive intervention costs $C_{\text{PM}}$, whereas an unscheduled in-service failure or warranty breakdown within the next $H = 30$ cycles incurs total unplanned cost $C_{\text{unplanned}} > C_{\text{PM}}$ (replacement part + towing, secondary damage, SLA/warranty penalty, downtime). Under expected-cost minimization, preventive replacement is triggered whenever the predicted horizon failure probability exceeds the cost-ratio threshold:

$$P(\text{RUL}_t \le H \mid x_{1:t}) = 1 - S_{\text{ens}}(H \mid x_{1:t}) \;\ge\; p^* = \frac{C_{\text{PM}}}{C_{\text{unplanned}}}$$

- **Concrete policy evaluation (`metrics_FD004_k6.json`):** With $C_{\text{PM}} = \text{€}1{,}500$ and $C_{\text{unplanned}} = \text{€}15{,}000$, the optimal action threshold is $p^* = \frac{1500}{15000} = 0.10$ (equivalently $S_{\text{ens}}(30) \le 0.90$, plotted as the horizontal line in Figure 2, right). On the 248 held-out `FD004` test engines at their final inspection cycle, this policy flags **`80 / 248` engines** for proactive service.
- A **point regressor** cannot evaluate $p^* = 0.10$ consistently across varying uncertainty regimes.
- A **near-failure-calibrated survival ensemble** maps directly to fleet triage tiers (`Green: P < 0.05`, `Amber / Plan Slot: 0.05 ≤ P < p*`, `Red / Pull Asset: P ≥ p*`) and enables direct expected warranty-reserve forecasting across an active fleet.

---

## 5. Stage 2: Real-World Wind Turbine SCADA (`CARE to Compare v6`, Zenodo `15846963`, 95 Events)

To stress-test how the Stage 1 survival pipeline transfers from simulated turbofan telemetry to noisy, real-world industrial fleets, Stage 2 evaluates **all 3 wind farms (`95` labeled anomaly/normal events across `47,019` hourly prediction windows)** in the public **CARE to Compare v6** SCADA benchmark (Zenodo `15846963`) — separating what works from where end-to-end supervised survival hits its data-regime boundary.

### 5.1 Stage 2a — Sim-to-Real Boundary (Pure SCADA, 4-Fold Leakage-Free OOF CV, Zero Clock Features)

We transferred the identical `ConvGRUSurvivalNet` + right-censored Weibull NLL backbone (`72 h` sliding windows, `30 d` TTF cap, `7 d` analytic horizon, `3`-model ensemble per fold across `4`-fold event-grouped OOF CV, **strictly zero clock / elapsed-time features** and operating-regime clustering `k=4` vs. `k=1` fit inside each training fold only):

| Wind Farm | Events (`Fault / Normal`) | Clean Avg Sensors | C-index (`k=4` vs. `k=1`) | 7d Win-AUROC (`k=4` vs. `k=1`) | Event-AUROC (`k=4`) | Fault RMSE | 90% Cov. (Width) | OOF ECE / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wind Farm A** *(onshore)* | `22` (`12F / 10N`) | `52` | **`0.5920`** (`+0.0124`) | **`0.6480`** (`+0.0591`) | **`0.6250`** | `10.92 d` | `87.0%` (`38.3 d`) | `0.0316 / 0.0785` |
| **Wind Farm B** *(offshore)* | `15` (`6F / 9N`) | `63` | `0.3722` (`−0.0139`) | `0.3593` (`+0.0020`) | `0.3148` | `13.04 d` | `80.2%` (`35.0 d`) | `0.0515 / 0.0635` |
| **Wind Farm C** *(offshore)* | `58` (`27F / 31N`) | `238` | `0.3546` (`−0.0442`) | `0.4447` (`+0.0040`) | `0.3405` | `14.40 d` | `77.1%` (`34.2 d`) | `0.0719 / 0.0758` |

**Engineering diagnosis of the sim-to-real boundary:**
- On onshore **Wind Farm A** (`22` events), regime-aware scaling (`k=4`) still yields a clear gain over global scaling (`+0.0591` 7-day Window-AUROC, `C-index 0.5920`, `Event-AUROC 0.6250`).
- On offshore **Wind Farm B** (`15` events, `63` sensors, only `6` fault events) and **Wind Farm C** (`58` events, `238` sensors, `27` diverse fault events), end-to-end supervised survival **collapses below chance** (`Event-AUROC 0.3148` and `0.3405`). With `63–238` sensor channels, very few fault events per fold, and heterogeneous failure modes (gearbox, generator, pitch, hydraulic, transformer), a supervised sequence model cannot learn generalizable failure signatures from fault labels alone without memorizing turbine-specific noise.

Raw Stage 2a artifacts: [`results/stage2_care/metrics_care_all_farms_v3.json`](results/stage2_care/metrics_care_all_farms_v3.json) · [`results/stage2_care/readme_table_care_all_farms_v3.md`](results/stage2_care/readme_table_care_all_farms_v3.md) · [`notebooks/stage2_care_wind_scada_rul_v3.ipynb`](notebooks/stage2_care_wind_scada_rul_v3.ipynb) · [`notebooks/stage2_care_multi_farm_v3.ipynb`](notebooks/stage2_care_multi_farm_v3.ipynb).

<details>
<summary>Stage 2a Out-of-Fold Diagnostic Plots (Wind Farms A, B, and C)</summary>

![Stage 2a Wind Farm A OOF Diagnostics](results/stage2_care/diagnostics_care_wind_farm_a_v3_cv.png)

![Stage 2a Wind Farm B OOF Diagnostics](results/stage2_care/diagnostics_care_wind_farm_b_v3_cv.png)

![Stage 2a Wind Farm C OOF Diagnostics](results/stage2_care/diagnostics_care_wind_farm_c_v3_cv.png)

</details>

### 5.2 Stage 2b — Unsupervised Normal-Behavior Models (NBM) · Zero Fault Labels

When failure labels are scarce and fault modes are diverse, industrial wind PHM relies on **Normal-Behavior Models (NBM)** trained **strictly on healthy `train_test == 'train'` SCADA** (zero fault labels used during fitting of scalers, 95%-variance PCA, or the Denoising Autoencoder). Anomalies are scored via `24 h` rolling reconstruction-residual z-scores calibrated against each turbine's healthy baseline:

![Stage 2b Unsupervised NBM Recovery Across All 95 CARE Events](results/stage2_care/diagnostics_stage2b_nbm_all_farms.png)

*Figure 3 — Stage 2b recovery across all 95 CARE wind-turbine events: (left) event-level AUROC comparing Stage 2a supervised ConvGRU vs. healthy-only PCA NBM and Denoising Autoencoder NBM; (center) Offshore Wind Farm C Event 55 rolling 24 h residual z-score spiking sharply above the 3σ warning threshold at fault onset (Day 2.0); (right) 95th-percentile Autoencoder residual separation across all 58 Farm C events (`31` normal vs. `27` fault, `AUROC = 0.7790`).*

| Wind Farm | Events (`F / N`) | Clean Avg Sensors | Stage 2a Supervised ConvGRU Event-AUROC | Stage 2b PCA NBM Event-AUROC *(Win / Pre-Onset)* | Stage 2b Autoencoder NBM Event-AUROC *(Win / Pre-Onset)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wind Farm A** | `22` (`12F / 10N`) | `52` | `0.6250` | **`0.9000`** *(Win: `0.6549` / Pre: `0.5583`)* | **`0.7000`** *(Win: `0.7059` / Pre: `0.4833`)* |
| **Wind Farm B** | `15` (`6F / 9N`) | `63` | `0.3148` | **`0.6111`** *(Win: `0.4602` / Pre: `0.4630`)* | **`0.6481`** *(Win: `0.5806` / Pre: `0.3704`)* |
| **Wind Farm C** | `58` (`27F / 31N`) | `238` | `0.3405` | **`0.7933`** *(Win: `0.7038` / Pre: `0.5090`)* | **`0.7790`** *(Win: `0.6789` / Pre: `0.4875`)* |

> **Important methodological disclosure (Onset Detection vs. Pre-Onset Prognostics):**
> - The headline Stage 2b `Event-AUROC` (`0.9000` / `0.6481` / `0.7933`) evaluates CARE's full `prediction` windows and therefore measures **in-event / fault-onset detection** (as illustrated by Event 55's sharp residual jump right at Day 2.0 in Figure 3, center).
> - Restricting evaluation **strictly to pre-onset timestamps (`t <= event_start`)** yields `prefault_event_auroc` of **`0.48–0.56`** on Wind Farms A & C (`0.5583 / 0.4833` on Farm A; `0.5090 / 0.4875` on Farm C) and **`0.37–0.46`** on 15-event Wind Farm B (`0.4630 / 0.3704`) — essentially random prior to onset. This transparently demarcates what `10-min` / hourly SCADA NBMs deliver in practice (reliable, label-free **fault-onset & health-state monitoring** across `238`-sensor offshore fleets) versus true multi-day pre-fault RUL estimation (which typically requires high-frequency CMS vibration/oil-debris channels or component-specific physics models).

Raw Stage 2b artifacts: [`results/stage2_care/metrics_stage2b_nbm_all_farms.json`](results/stage2_care/metrics_stage2b_nbm_all_farms.json) · [`results/stage2_care/readme_table_stage2b_nbm_all_farms.md`](results/stage2_care/readme_table_stage2b_nbm_all_farms.md) · [`notebooks/stage2b_care_nbm_autoencoder.ipynb`](notebooks/stage2b_care_nbm_autoencoder.ipynb).

---

## 6. Position in the Engineering Digital Thread

This repository forms **Stage 4** of a connected four-stage durability & prognostics showcase on [`xallace.github.io`](https://xallace.github.io/#digital-thread):

1. **Mechanical Design & DFM:** [`topology-dfm-lab`](https://github.com/xallace/topology-dfm-lab) · [`tolerance-stack-lab`](https://github.com/xallace/tolerance-stack-lab) · [`pla100-mbd-studio`](https://github.com/xallace/pla100-mbd-studio)
2. **Operating Load Spectra:** [`vehicle-dynamics-labs`](https://xallace.github.io/vehicle-dynamics-labs/) (10-module Mitschke/Wallentowitz chassis & road-PSD suite)
3. **First-Principles Fatigue Physics (OpenRSI Physics Commons):** [`pc506-316l-fatigue-initiation`](https://github.com/xallace/pc506-316l-fatigue-initiation) (`PC-506`) · [`physics-commons-fcg-olul3`](https://github.com/xallace/physics-commons-fcg-olul3) (`FCG-OLUL-3`) · [`physics-commons-mfx-np15`](https://github.com/xallace/physics-commons-mfx-np15) (`MFX-NP-15`)
4. **Probabilistic RUL & Telemetry ML:** **`probabilistic-rul-phm`** *(this repository — Stage 1 C-MAPSS + Stage 2 CARE Wind SCADA)*

---

## 7. Roadmap

- ~~**Stage 1 — Multi-Regime Censored Survival (`NASA C-MAPSS FD004`):**~~ Completed & independently CPU-verified (`13.96` capped RMSE, `1132.1` PHM / `−71.0%`, `Brier@30c = 0.0264`).
- ~~**Stage 2 — Real-World Wind-Turbine SCADA (`CARE to Compare v6`, Zenodo `15846963`, 95 Events):**~~ Completed — documented Stage 2a supervised sim-to-real boundary (`0.625 / 0.315 / 0.341`) and Stage 2b healthy-only NBM recovery (`0.900 / 0.648 / 0.793`) with explicit pre-onset disclosure.
- **Stage 3 — Physics-Coupled Load-Spectrum Prognostics:** Fuse variable-amplitude load spectra generated by [`Vehicle Dynamics Labs`](https://xallace.github.io/vehicle-dynamics-labs/) and sequence-effect crack-growth physics from [`physics-commons-fcg-olul3`](https://github.com/xallace/physics-commons-fcg-olul3) (`FCG-OLUL-3` overload/underload strip-yield retardation) as physics-informed wear features feeding the survival model.

---

## 8. Repository Structure & Reproducibility

```text
probabilistic-rul-phm/
├── notebooks/
│   ├── stage1_probabilistic_rul_FD004_k6_v2.ipynb # Stage 1: complete 5/5-cell v2 k=6 pipeline (Colab + local fallback)
│   ├── FD004_ablation_k1.ipynb                    # Stage 1: global-scaling (k=1) standalone replicate + provenance note
│   ├── stage2_care_wind_scada_rul_v3.ipynb        # Stage 2a: Wind Farm A 4-fold OOF CV (pure SCADA, zero clock features)
│   ├── stage2_care_multi_farm_v3.ipynb            # Stage 2a: Cross-fleet Farms A/B/C supervised survival benchmark (95 events)
│   └── stage2b_care_nbm_autoencoder.ipynb         # Stage 2b: Healthy-only PCA & Denoising Autoencoder NBM (95 events)
├── results/
│   ├── metrics_FD004_k6.json                      # Raw Stage 1 v2 k=6 JSON (capped, uncapped, calibration, decision policy)
│   ├── readme_table_FD004_k6.md                   # Raw Stage 1 v2 k=6 markdown metrics table
│   ├── ablation_FD004_k1_vs_k6_v2.md              # Raw provenance-guarded k=1 (replicate) vs k=6 (v2) table
│   ├── ablation_FD004_verified.json               # Provenance-audited JSON covering v2 k=6 + both k=1 runs
│   ├── ablation_FD004_verified.md                 # Provenance-audited markdown report & run-to-run spread
│   ├── ablation_FD004_k1_vs_k6_chart.png          # Verified Stage 1 k=1 vs k=6 (v2) comparison chart
│   ├── diagnostics_FD004_k6.png                   # Raw Stage 1 v2 k=6 3-panel diagnostic plot
│   ├── calibration_quantile_FD004_k6.png          # Raw Stage 1 v2 k=6 equal-count calibration curve
│   ├── calibration_quantile_FD004_k1.png          # Stage 1 equal-count calibration (k=1 standalone replicate)
│   ├── calibration_quantile_FD004_k1_run1.png     # Stage 1 equal-count calibration (k=1 primary run)
│   └── stage2_care/
│       ├── metrics_care_all_farms_v3.json         # Raw Stage 2a 3-farm 4-fold OOF CV metrics (95 events)
│       ├── readme_table_care_all_farms_v3.md      # Stage 2a cross-fleet summary table
│       ├── diagnostics_care_wind_farm_a_v3_cv.png # Stage 2a Wind Farm A OOF diagnostics
│       ├── diagnostics_care_wind_farm_b_v3_cv.png # Stage 2a Wind Farm B OOF diagnostics
│       ├── diagnostics_care_wind_farm_c_v3_cv.png # Stage 2a Wind Farm C OOF diagnostics
│       ├── metrics_stage2b_nbm_all_farms.json     # Raw Stage 2b PCA & Autoencoder NBM metrics (full + pre-onset)
│       ├── readme_table_stage2b_nbm_all_farms.md  # Stage 2b NBM vs Stage 2a comparison table
│       └── diagnostics_stage2b_nbm_all_farms.png  # Stage 2b 3-panel NBM recovery & residual diagnostics
├── requirements.txt
├── LICENSE
└── README.md
```

### Quickstart (Google Colab GPU or Local PyTorch)

```bash
pip install -r requirements.txt
jupyter notebook notebooks/stage1_probabilistic_rul_FD004_k6_v2.ipynb
```

- **Local execution without Colab:** The Stage 1 notebooks guard `from google.colab import drive` with `try/except ImportError` and fall back automatically to `OUT_DIR = "./rul_results"`.
- **Datasets:** Stage 1 downloads `NASA C-MAPSS` via `kagglehub` (`behrad3d/nasa-cmaps`, ~3–4 min for 5 members on a single T4 GPU). Stage 2 downloads `CARE to Compare v6` directly from Zenodo (`15846963`).
