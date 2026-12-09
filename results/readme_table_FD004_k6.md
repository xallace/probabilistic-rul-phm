### FD004_k6 (v2) — 5-Model Conv-GRU Weibull Ensemble (`n_op_clusters=6`, `censor=25%`)

| Metric | Capped Test RUL (`<= 130c`) | Uncapped Official Test RUL |
| :--- | :---: | :---: |
| Median RUL RMSE (final cycle) | 13.96 cycles | 24.93 cycles |
| Median RUL MAE (final cycle) | 9.74 cycles | 17.17 cycles |
| NASA Asymmetric PHM Score | 1132.1 | 3836.4 |
| Concordance Index (C-index) | 0.9059 | 0.8872 |
| 90% Interval Coverage (`P5-P95`) | 96.4% | 78.2% |
| Mean / Median 90% Interval Width | 53.63 / 59.14 cycles | 53.63 / 59.14 cycles |
| Brier Score @ 30c (final cycle, exact) | 0.0264 | 0.0264 |
| Val / Test ECE @ 30c (all windows) | 0.0145 / 0.0054 | — |
| Val / Test Brier @ 30c (all windows) | 0.0198 / 0.0075 | — |
