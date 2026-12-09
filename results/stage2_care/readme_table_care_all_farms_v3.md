### Stage 2 Cross-Fleet Summary (v3, Leakage-Free 4-Fold OOF CV, Pure SCADA)
*`k=4` Regime-Aware (delta vs. `k=1` Global in parentheses). Zero clock/elapsed-time features.*

| Wind Farm | Events (Fault/Normal) | C-index (`k=4` vs `k=1`) | 7d Win-AUROC (`k=4` vs `k=1`) | Event-AUROC | Fault RMSE | 90% Cov. (Width) | OOF ECE / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wind Farm A** | 22 (12F / 10N) | 0.5920 (+0.0124) | 0.6480 (+0.0591) | 0.6250 | 10.92d | 87.0% (38.3d) | 0.0316 / 0.0785 |
| **Wind Farm B** | 15 (6F / 9N) | 0.3722 (-0.0139) | 0.3593 (+0.0020) | 0.3148 | 13.04d | 80.2% (35.0d) | 0.0515 / 0.0635 |
| **Wind Farm C** | 58 (27F / 31N) | 0.3546 (-0.0442) | 0.4447 (+0.0040) | 0.3405 | 14.40d | 77.1% (34.2d) | 0.0719 / 0.0758 |
