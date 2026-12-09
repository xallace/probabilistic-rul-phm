# Probabilistic RUL & Telemetry PHM (`Stage 1`)

**Probabilistic Remaining Useful Life (RUL) survival forecasting from multi-sensor telemetry under shifting operating regimes and right-censored fleet histories.**

[![Benchmark](https://img.shields.io/badge/Benchmark-NASA%20C--MAPSS%20FD004-56a8e4?style=flat-square)](#verified-nasa-c-mapss-fd004-ablation)
[![NASA PHM Score](https://img.shields.io/badge/NASA%20PHM%20Score-1134.2%20(%E2%88%9270.9%25)-58b691?style=flat-square)](#verified-nasa-c-mapss-fd004-ablation)
[![Median RMSE](https://img.shields.io/badge/Median%20RUL%20RMSE-13.96%20cycles%20(%E2%88%9234.1%25)-58b691?style=flat-square)](#verified-nasa-c-mapss-fd004-ablation)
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
   ├─► 2× Conv1d (kernel=3, 64 ch, BatchNorm1d, GELU, Dropout 0.2)
   ├─► 2-Layer GRU (hidden_dim=64, dropout=0.2)
   └─► LayerNorm → MLP(64→32→2) → Weibull Parameters:
         α = 15 · softplus(z_α) + 1.0   (scale, cycles)
         β = 0.6 + 7.4 · sigmoid(z_β)   (shape; β > 1 encodes wear-out aging)
   │
   ▼ Mixture Survival Curve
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
- **Dataset:** NASA C-MAPSS **`FD004`** — the hardest multi-regime, multi-fault subset (**249 training engines** / 61,249 cycles; **248 held-out test engines** / 41,214 cycles; **6 operating conditions**; **2 fault modes**: HPC & Fan degradation).
- **Target Convention:** Standard **piecewise-linear RUL capped at 130 cycles** applied consistently to both train and test ground truth.
- **Ablation Variable:** Identical 5-model Conv-GRU Weibull ensemble, identical asset split, identical 25% right-censoring, and identical seed (`42`) — changing **only** `n_op_clusters` from `k = 1` (global z-score scaling) to `k = 6` (operating-regime-conditioned z-score scaling).

| Metric | Global Scaling (`k=1`) | Regime-Aware (`k=6`) | Improvement (`k=6` vs. `k=1`) |
| :--- | :---: | :---: | :---: |
| **Median RUL RMSE (final cycle)** | `21.18` cycles | **`13.96` cycles** | **`−34.1%`** (`−7.22` cycles) |
| **Median RUL MAE (final cycle)** | `15.60` cycles | **`9.74` cycles** | **`−37.6%`** (`−5.86` cycles) |
| **NASA Asymmetric PHM Score** | `3903.1` | **`1134.2`** | **`−70.9%`** (`−2768.9`) |
| **Concordance Index (C-index)** | `0.8479` | **`0.9059`** | **`+0.0580`** |
| **90% Interval Coverage (`P5–P95`)** | `90.3%` | **`96.4%`** | `+6.1 pp` (conservative safety margin) |
| **Brier Score @ 30 cycles (final cycle)** | `0.0537` | **`0.0264`** | **`−50.8%`** (`−0.0273`) |
| **Val / Test Brier @ 30 cycles (all windows)** | `0.0325 / 0.0126` | **`0.0199 / 0.0075`** | **`−38.8% / −40.5%`** |
| **Val / Test ECE @ 30 cycles (all windows)** | `0.0262 / 0.0018` | **`0.0148 / 0.0050`** | Both `< 0.005` on test |

> **Reproducibility check:** An independent standalone rerun of the `k=1` ablation (`notebooks/FD004_ablation_k1.ipynb`) yielded `RMSE = 21.27`, `MAE = 15.90`, `PHM = 3915.1`, `C-index = 0.8468`, `Brier @ 30c = 0.0548` — confirming `< 0.5%` GPU run-to-run variance. Full structured results and provenance notes are recorded in [`results/ablation_FD004_verified.json`](results/ablation_FD004_verified.json) and [`results/ablation_FD004_verified.md`](results/ablation_FD004_verified.md).

### Diagnostic Visuals

![NASA C-MAPSS FD004 k=1 vs k=6 Ablation Summary](results/ablation_FD004_k1_vs_k6_chart.png)

*Figure 1 — Quantitative impact of KMeans operating-regime normalization (`k=6`) vs. global standardization (`k=1`) on held-out `FD004` engines. Removing operating-point variance cuts the asymmetric NASA PHM score by 70.9% (drastically suppressing dangerous late predictions) and halves the 30-cycle Brier score.*

![FD004 k=6 Three-Panel Diagnostics: Trajectory, Survival Curve, Calibration](results/diagnostics_FD004_k6.png)

*Figure 2 — Regime-aware (`k=6`) diagnostic suite on held-out `FD004`: (left) Unit 25 RUL trajectory with 50% and 90% ensemble credible bands tracking true RUL; (center) continuous mixture survival curve $S(\tau)$ at the final inspection cycle (`P(Fail <= 30c) = 30.69%`, true RUL = 39 cycles); (right) reliability diagram for 30-cycle failure risk.*

<details>
<summary>Baseline Equal-Count Calibration Curves (<code>k=1</code> Ablation Runs)</summary>

| `k=1` Primary Run (`RMSE 21.18`, `Brier 0.0537`) | `k=1` Standalone Replicate (`RMSE 21.27`, `Brier 0.0548`) |
| :---: | :---: |
| ![k=1 Run 1 Calibration](results/calibration_quantile_FD004_k1_run1.png) | ![k=1 Replicate Calibration](results/calibration_quantile_FD004_k1.png) |

</details>

---

## 4. From Calibrated Survival Risk to Maintenance & Warranty Decisions

Why does **calibration** (`Brier @ 30c = 0.0264`, `Test ECE = 0.0050`) matter as much as RMSE in production reliability engineering?

Suppose a planned preventive intervention costs $C_{\text{PM}}$ (scheduled bay slot + part replacement), whereas an unscheduled in-service failure or warranty breakdown within the next $H = 30$ cycles costs $C_{\text{CM}} \gg C_{\text{PM}}$ (towing, secondary damage, SLA/warranty penalty, downtime). Under expected-cost minimization, preventive replacement is triggered whenever the predicted horizon failure risk exceeds the cost-ratio threshold:

$$P(\text{RUL}_t \le H \mid x_{1:t}) = 1 - S_{\text{ens}}(H \mid x_{1:t}) \;\ge\; p^* = \frac{C_{\text{PM}}}{C_{\text{PM}} + C_{\text{CM}}}$$

- **Example:** If planned service costs `€1,500` and an unplanned field failure / warranty claim costs `€13,500`, the optimal action threshold is $p^* = \frac{1500}{1500 + 13500} = 0.10$ (`10%` risk within 30 cycles).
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
│   ├── stage1_probabilistic_rul_FD004_k6.ipynb   # Regime-aware (k=6) full pipeline & diagnostics
│   └── FD004_ablation_k1.ipynb                   # Global-scaling (k=1) ablation notebook
├── results/
│   ├── ablation_FD004_verified.json              # Single-source-of-truth verified metrics & provenance
│   ├── ablation_FD004_verified.md                # Markdown ablation report & replicate check
│   ├── ablation_FD004_k1_vs_k6_chart.png         # Verified k=1 vs k=6 comparison chart
│   ├── diagnostics_FD004_k6.png                  # Genuine k=6 3-panel diagnostic output (Cell 15)
│   ├── calibration_quantile_FD004_k1.png         # Equal-count calibration (k=1 replicate)
│   └── calibration_quantile_FD004_k1_run1.png    # Equal-count calibration (k=1 primary run)
├── requirements.txt
├── LICENSE
└── README.md
```

### Quickstart (Google Colab GPU or Local PyTorch)

```bash
pip install -r requirements.txt
jupyter notebook notebooks/stage1_probabilistic_rul_FD004_k6.ipynb
```

Dataset download uses `kagglehub` (`behrad3d/nasa-cmaps`). On a single NVIDIA T4 GPU (Google Colab), training all 5 ensemble members on `FD004` (`25` epochs each) takes ~3–4 minutes.
