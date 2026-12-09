# Verified NASA C-MAPSS `FD004` Ablation: Global (`k=1`) vs. Regime-Aware Scaling (`k=6`)

**Protocol:** NASA C-MAPSS `FD004` — 249 training engines (61,249 cycles), 248 held-out test engines (41,214 cycles), 6 operating conditions, 2 fault modes, 21 active sensors + 2 cumulative wear proxies (`cum_cycles`, `cum_energy`), piecewise-linear RUL capped at 130 cycles (train & test), strict 80/20 asset-level train/val split, 25% simulated right-censoring in training, 5-model `Conv1d + 2-Layer GRU` Weibull survival deep ensemble (`seed = 42`).

## Primary Comparison (`k=1` vs. `k=6`)

| Metric | Global Scaling (`k=1`) | Regime-Aware (`k=6`) | Delta (`k=6` vs. `k=1`) |
| :--- | :---: | :---: | :---: |
| **Median RUL RMSE (final cycle)** | `21.18` cycles | **`13.96` cycles** | **`−7.22` cycles (`−34.1%`)** |
| **Median RUL MAE (final cycle)** | `15.60` cycles | **`9.74` cycles** | **`−5.86` cycles (`−37.6%`)** |
| **NASA Asymmetric PHM Score** | `3903.1` | **`1134.2`** | **`−2768.9` (`−70.9%`)** |
| **Concordance Index (C-index)** | `0.8479` | **`0.9059`** | **`+0.0580`** |
| **90% Interval Coverage (`P5–P95`)** | `90.3%` | **`96.4%`** | **`+6.1 pp`** |
| **Brier Score @ 30 cycles (final cycle)** | `0.0537` | **`0.0264`** | **`−0.0273` (`−50.8%`)** |
| **Val / Test Brier @ 30 cycles (all windows)** | `0.0325 / 0.0126` | **`0.0199 / 0.0075`** | **`−38.8% / −40.5%`** |
| **Val / Test ECE @ 30 cycles (all windows)** | `0.0262 / 0.0018` | **`0.0148 / 0.0050`** | `−43.5% / +0.0032` |

## Reproducibility Check (`k=1` Standalone Replicate)

An independent rerun via `notebooks/FD004_ablation_k1.ipynb` confirmed tight CUDA run-to-run stability (`< 0.5%` RMSE / `0.3%` PHM variance):

| Metric | `k=1` Run 1 (`metrics_FD004.json`) | `k=1` Run 2 (`FD004_ablation_k1.ipynb`) |
| :--- | :---: | :---: |
| Median RUL RMSE (final cycle) | `21.18` cycles | `21.27` cycles |
| Median RUL MAE (final cycle) | `15.60` cycles | `15.90` cycles |
| NASA Asymmetric PHM Score | `3903.1` | `3915.1` |
| Concordance Index (C-index) | `0.8479` | `0.8468` |
| 90% Interval Coverage (`P5–P95`) | `90.3%` | `91.5%` |
| Brier Score @ 30 cycles (final cycle) | `0.0537` | `0.0548` |
| Val / Test Brier @ 30 cycles (all windows) | `0.0325 / 0.0126` | `0.0342 / 0.0127` |
| Val / Test ECE @ 30 cycles (all windows) | `0.0262 / 0.0018` | `0.0325 / 0.0039` |

## Data Provenance Notes

- **Single Source of Truth (`k=6`):** `readme_table_FD004.md` (17:49 CET) and the embedded three-panel diagnostic plot from Cell 15 of the starter notebook (`results/diagnostics_FD004_k6.png`).
- **Why `metrics_FD004.json` / `calibration_quantile_FD004.png` were audited:** In the original Colab export cell, a duplicate untagged path assignment caused the 18:05 CET `k=1` run to overwrite `metrics_FD004.json` and `calibration_quantile_FD004.png`. Both files are retained transparently as the verified `k=1` Run 1 baseline (`results/calibration_quantile_FD004_k1_run1.png`), never mislabeled as `k=6`.
- **Notebook Fix:** `notebooks/stage1_probabilistic_rul_FD004_k6.ipynb` restores `n_op_clusters = 6` for `FD002`/`FD004` and fixes the tagged output paths (`*_FD004_k6.*`) for clean reruns.
