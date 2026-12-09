### Stage 2b: Unsupervised Normal-Behavior Models (NBM) vs. Supervised Survival Across All 3 CARE Wind Farms (95 Events)
*Zero fault labels used during NBM training: scalers, PCA (95% var), and Denoising Autoencoder fit strictly on healthy `train_test == 'train'` SCADA.*

| Wind Farm | Events | Clean Avg Sensors | Stage 2a Supervised ConvGRU Event-AUROC | Stage 2b PCA NBM Event-AUROC | Stage 2b Autoencoder NBM Event-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wind Farm A** | 22 (12F / 10N) | 52 | 0.6250 | **0.9000** (Win: 0.6549) | **0.7000** (Win: 0.7059) |
| **Wind Farm B** | 15 (6F / 9N) | 63 | 0.3148 | **0.6111** (Win: 0.4602) | **0.6481** (Win: 0.5806) |
| **Wind Farm C** | 58 (27F / 31N) | 238 | 0.3405 | **0.7933** (Win: 0.7038) | **0.7790** (Win: 0.6789) |
