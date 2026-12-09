# Provenance-Audited NASA C-MAPSS `FD004` Ablation: Global (`k=1`) vs. Regime-Aware Scaling (`k=6`, v2)

**Protocol:** NASA C-MAPSS `FD004` — 249 training engines (61,249 cycles), 248 held-out test engines (41,214 cycles, official uncapped test RUL range `[6, 195]` cycles), 6 operating conditions, 2 fault modes, 21 active sensors + 2 cumulative wear proxies (`cum_cycles`, `cum_energy`), piecewise-linear RUL capped at 130 cycles during training, strict 80/20 asset-level train/val split (`200` train / `49` val), 25% simulated right-censoring in training (`51/200` units), 5-model `Conv1d + 2-Layer GRU` Weibull survival deep ensemble (`seed = 42`, exact analytic $S_{\text{ens}}(30.0)$ in v2).

## 1. Regime-Aware (`k=6`, v2): Capped vs. Uncapped Official Test RUL

Raw artifact: [`results/metrics_FD004_k6.json`](metrics_FD004_k6.json) · [`results/readme_table_FD004_k6.md`](readme_table_FD004_k6.md)

| Metric | Capped Test RUL (`<= 130c`) | Uncapped Official Test RUL |
| :--- | :---: | :---: |
| **Median RUL RMSE (final cycle)** | **`13.96` cycles** | `24.93` cycles |
| **Median RUL MAE (final cycle)** | **`9.74` cycles** | `17.17` cycles |
| **NASA Asymmetric PHM Score** | **`1132.1`** | `3836.4` |
| **Concordance Index (C-index)** | **`0.9059`** | `0.8872` |
| **90% Interval Coverage (`P5–P95`)** | **`96.4%`** | `78.2%` |
| **Mean / Median 90% Interval Width** | **`53.63` / `59.14` cycles** | `53.63` / `59.14` cycles |
| **Brier Score @ 30c (final cycle, exact)** | **`0.0264`** | **`0.0264`** |
| **Val / Test ECE @ 30c (all windows)** | `0.0145 / 0.0054` | — |
| **Val / Test Brier @ 30c (all windows)** | `0.0198 / 0.0075` | — |

> **Why capped and uncapped test metrics differ:** Because training targets follow the piecewise-linear 130-cycle cap, the model cannot extrapolate healthy-regime RUL beyond `~130` cycles (`FD004` test ground truth reaches `195` cycles), which inflates uncapped RMSE/MAE/PHM and lowers uncapped 90% coverage (`78.2%`). Near-failure horizon risk (`Brier @ 30c = 0.0264`) is strictly invariant to the 130-cycle upper cap.

## 2. Controlled Ablation (`k=1` vs. `k=6` v2, Capped `<= 130c` Test RUL)

Raw v2 comparison table (vs. standalone replicate): [`results/ablation_FD004_k1_vs_k6_v2.md`](ablation_FD004_k1_vs_k6_v2.md)

| Metric | Global `k=1` (Run 1) | Global `k=1` (Standalone Replicate) | Regime-Aware `k=6` (v2) | Delta (`k=6` vs. `k=1` Run 1 / Replicate) |
| :--- | :---: | :---: | :---: | :---: |
| **Median RUL RMSE (final cycle)** | `21.18` c | `21.27` c | **`13.96` c** | **`−34.1%`** / **`−34.4%`** |
| **Median RUL MAE (final cycle)** | `15.60` c | `15.90` c | **`9.74` c** | **`−37.6%`** / **`−38.7%`** |
| **NASA Asymmetric PHM Score** | `3903.1` | `3915.1` | **`1132.1`** | **`−71.0%`** / **`−71.1%`** |
| **Concordance Index (C-index)** | `0.8479` | `0.8468` | **`0.9059`** | **`+0.0580`** / **`+0.0591`** |
| **90% Interval Coverage (`P5–P95`)** | `90.3%` | `91.5%` | **`96.4%`** | `+6.1 pp` / `+4.9 pp` |
| **Mean 90% Interval Width** | — | — | **`53.63` c** | — |
| **Brier Score @ 30c (final cycle)** | `0.0537` | `0.0548` | **`0.0264`** | **`−50.8%`** / **`−51.8%`** |
| **Val / Test Brier @ 30c (all windows)** | `0.0325 / 0.0126` | `0.0342 / 0.0127` | **`0.0198 / 0.0075`** | `−39.1% / −40.5%` (vs. Run 1) |
| **Val / Test ECE @ 30c (all windows)** | `0.0262 / 0.0018` | `0.0325 / 0.0039` | `0.0145 / 0.0054` | Val lower (`k=6`); Test ECE slightly lower for `k=1` |

## 3. Run-to-Run Spread & Provenance Audit

- **Run-to-run spread (`k=1` standalone replicate vs. Run 1):** `< 0.5%` relative difference holds specifically for **RMSE (`0.42%`)**, **NASA PHM Score (`0.31%`)**, and **C-index (`0.13%`)**. Secondary metrics vary more across CUDA runs: **MAE (`1.92%`)**, **Brier @ 30c (`2.05%`)**, **Val Brier (`5.23%`)**, and small-magnitude **ECE** (`Val 0.0262 vs 0.0325`, `Test 0.0018 vs 0.0039`).
- **Calibration trade-off (ECE vs. Brier):** On all test windows, `k=1` achieved slightly lower overall ECE (`0.0018` primary / `0.0039` replicate vs. `0.0054` for `k=6`), whereas `k=6` reduced final-cycle Brier@30c by **~51%** (`0.0537 / 0.0548 → 0.0264`) and all-window test Brier by **~41%** (`0.0126 / 0.0127 → 0.0075`), reflecting much sharper probability discrimination near failure.
- **Provenance audit:** All v2 `k=6` metrics and plots (`metrics_FD004_k6.json`, `diagnostics_FD004_k6.png`, `calibration_quantile_FD004_k6.png`) originate from a complete 5/5-cell execution of [`notebooks/stage1_probabilistic_rul_FD004_k6_v2.ipynb`](../notebooks/stage1_probabilistic_rul_FD004_k6_v2.ipynb). A markdown callout at the bottom of [`notebooks/FD004_ablation_k1.ipynb`](../notebooks/FD004_ablation_k1.ipynb) documents why its auto-generated table compared `k=1` vs. `k=1` (due to an earlier overwritten `metrics_FD004.json`) and points to [`results/ablation_FD004_k1_vs_k6_v2.md`](ablation_FD004_k1_vs_k6_v2.md).
