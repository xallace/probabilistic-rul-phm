### NASA C-MAPSS FD004 Ablation: Global (`k=1`) vs. Regime-Aware Scaling (`k=6`, v2)
*Piecewise-linear RUL capped at 130 cycles (train & test), 5-model Conv-GRU Weibull ensemble, 25% right-censored training engines.*

| Metric | Global Scaling (`k=1`) | Regime-Aware (`k=6`, v2) | Delta (`k=6` vs `k=1`) |
| :--- | :---: | :---: | :---: |
| Median RUL RMSE (cycles) | 21.27 | 13.96 | -7.31 |
| Median RUL MAE (cycles) | 15.90 | 9.74 | -6.16 |
| NASA Asymmetric PHM Score | 3915.1 | 1132.1 | -2783.0 |
| Concordance Index (C-index) | 0.8468 | 0.9059 | +0.0591 |
| 90% Coverage (`P5-P95`) | 91.5% | 96.4% | +4.9 pp |
| Mean 90% Interval Width (cycles) | — | 53.63 | — |
| Brier Score @ 30c (final cycle) | 0.0548 | 0.0264 | -0.0284 |
| Test ECE @ 30c (all windows) | 0.0039 | 0.0054 | +0.0015 |
