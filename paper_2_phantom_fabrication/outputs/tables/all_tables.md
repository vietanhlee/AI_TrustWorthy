# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 62.42 ± 1.00 | 0.78 ± 0.42 | 0.01 ± 0.01 | 7.51 | 0.00 | 34.81 |
| RT-DETR (Gaussian_Noise) | 58.58 ± 0.90 | 0.89 ± 0.42 | 0.01 ± 0.01 | 7.11 | 24.81 | 34.81 |
| RT-DETR (Untargeted_PGD) | 6.88 ± 1.22 | 20.67 ± 0.82 | 1.23 ± 0.21 | 109.65 | 73.64 | 34.81 |
| RT-DETR (EQF) | 5.07 ± 0.25 | 99.78 ± 0.16 | 19.37 ± 0.43 | 27.56 | 66.63 | 34.81 |
| RT-DETR (DQF) | 10.48 ± 1.32 | 99.67 ± 0.00 | 18.72 ± 0.42 | 31.96 | 62.66 | 34.81 |
| YOLOv8 (Clean) | 39.85 ± 1.84 | -- | -- | 3.66 | -- | 14.80 |
| YOLOv8 (Targeted_Fabrication) | 4.20 ± 0.27 | 84.89 | 1.91 | 6.78 | -- | 14.80 |

## Table 2: Sensitivity & Dose-Response Sweeps

| Sweep Type | Setting | Attack | mAP@50 (%) | ASR (%) | Phantoms / Img | Total Phantoms | Displacement (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PGD Steps (T) | steps_2 | EQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_2 | DQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_4 | EQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_4 | DQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_8 | EQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_8 | DQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_15 | EQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_15 | DQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_30 | EQF | -- | -- | -- | -- | -- |
| PGD Steps (T) | steps_30 | DQF | -- | -- | -- | -- | -- |
| Dose-Response (K_bg) | k_5 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_5 | EQF_Preserve | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_10 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_10 | EQF_Preserve | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_25 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_25 | EQF_Preserve | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_50 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_50 | EQF_Preserve | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_100 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_100 | EQF_Preserve | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_200 | EQF | -- | -- | -- | -- | 0.00 |
| Dose-Response (K_bg) | k_200 | EQF_Preserve | -- | -- | -- | -- | 0.00 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 100.00 | +0.00 | 0.00 | 19.43 | 0.00 | 18.80 | 0.281 |
| Standard NMS (IoU=0.50) | 95.02 | -0.13 | 6.91 | 18.04 | 23.46 | 14.33 | 0.753 |
| DIoU-NMS (IoU=0.50) | 95.48 | -0.10 | 6.31 | 18.15 | 21.80 | 14.64 | 0.528 |
| Soft-NMS (sigma=0.50) | 90.70 | -0.62 | 15.69 | 16.34 | 36.47 | 11.89 | 0.659 |
| Containment-NMS (IoMin=0.50) | 84.96 | -1.85 | 20.87 | 15.33 | 48.53 | 9.63 | 0.413 |
| Threshold Elevation (tau=0.50) | 62.72 | -7.00 | 49.01 | 9.88 | 41.98 | 10.86 | 0.287 |
| Spatial DBSCAN (eps=0.15) | 44.27 | -17.81 | 76.53 | 4.54 | 85.60 | 2.69 | 2.301 |
| SQD-Filter (dist=0.15) | 66.88 | -5.69 | 53.61 | 8.99 | 68.64 | 5.87 | 0.239 |
