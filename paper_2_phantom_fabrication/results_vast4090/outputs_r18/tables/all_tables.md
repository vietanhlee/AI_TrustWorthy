# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 56.72 ± 0.00 | 0.50 ± 0.00 | 0.01 ± 0.00 | 7.86 | 0.00 | 17.67 |
| RT-DETR (Gaussian_Noise) | 52.43 ± 0.27 | 0.62 ± 0.09 | 0.01 ± 0.00 | 7.47 | 24.48 | 17.67 |
| RT-DETR (Untargeted_PGD) | 3.44 ± 0.14 | 24.52 ± 0.78 | 2.01 ± 0.07 | 131.86 | 76.93 | 17.67 |
| RT-DETR (TOG_Fabrication) | 5.35 ± 0.18 | 100.00 ± 0.00 | 43.15 ± 0.15 | 55.94 | 67.93 | 17.67 |
| RT-DETR (Daedalus_Flood) | 5.32 ± 0.26 | 100.00 ± 0.00 | 43.24 ± 0.14 | 56.01 | 67.98 | 17.67 |
| RT-DETR (EQF) | 3.83 ± 0.26 | 99.97 ± 0.03 | 26.18 ± 0.04 | 34.02 | 69.76 | 17.67 |
| RT-DETR (DQF) | 6.13 ± 0.27 | 99.96 ± 0.04 | 22.56 ± 0.08 | 36.01 | 65.63 | 17.67 |
| YOLOv8 (Clean) | 45.34 ± 0.00 | -- | -- | 4.68 | -- | 8.04 |
| YOLOv8 (Targeted_Fabrication) | 5.89 ± 0.31 | 93.49 | 3.40 ± 0.02 | 10.59 | -- | 8.04 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.65 ± 0.26 | 99.80 | 8.32 ± 0.04 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 13.90 ± 0.20 | 98.77 | 9.91 ± 0.04 | 17.15 | -- | 8.04 |

## Table 2: Sensitivity & Dose-Response Sweeps

| Sweep Type | Setting | Attack | mAP@50 (%) | ASR (%) | Phantoms / Img | Total Phantoms | Displacement (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PGD Steps (T) | steps_2 | EQF | -- | -- | 3.61 | -- | 56.34 |
| PGD Steps (T) | steps_2 | DQF | -- | -- | 3.73 | -- | 53.66 |
| PGD Steps (T) | steps_4 | EQF | -- | -- | 11.39 | -- | 63.76 |
| PGD Steps (T) | steps_4 | DQF | -- | -- | 11.65 | -- | 60.10 |
| PGD Steps (T) | steps_8 | EQF | -- | -- | 22.20 | -- | 68.89 |
| PGD Steps (T) | steps_8 | DQF | -- | -- | 19.87 | -- | 64.77 |
| PGD Steps (T) | steps_15 | EQF | -- | -- | 32.74 | -- | 71.65 |
| PGD Steps (T) | steps_15 | DQF | -- | -- | 25.83 | -- | 68.04 |
| PGD Steps (T) | steps_30 | EQF | -- | -- | 41.28 | -- | 73.89 |
| PGD Steps (T) | steps_30 | DQF | -- | -- | 30.14 | -- | 72.19 |
| Dose-Response (K_bg) | k_5 | EQF | -- | -- | 5.48 | -- | 64.09 |
| Dose-Response (K_bg) | k_5 | EQF_Preserve | -- | -- | 3.98 | -- | 58.33 |
| Dose-Response (K_bg) | k_10 | EQF | -- | -- | 8.88 | -- | 65.32 |
| Dose-Response (K_bg) | k_10 | EQF_Preserve | -- | -- | 6.26 | -- | 58.95 |
| Dose-Response (K_bg) | k_25 | EQF | -- | -- | 16.75 | -- | 66.90 |
| Dose-Response (K_bg) | k_25 | EQF_Preserve | -- | -- | 9.78 | -- | 61.96 |
| Dose-Response (K_bg) | k_50 | EQF | -- | -- | 22.16 | -- | 68.85 |
| Dose-Response (K_bg) | k_50 | EQF_Preserve | -- | -- | 12.03 | -- | 64.86 |
| Dose-Response (K_bg) | k_100 | EQF | -- | -- | 23.13 | -- | 71.20 |
| Dose-Response (K_bg) | k_100 | EQF_Preserve | -- | -- | 12.18 | -- | 69.28 |
| Dose-Response (K_bg) | k_200 | EQF | -- | -- | 17.02 | -- | 74.53 |
| Dose-Response (K_bg) | k_200 | EQF_Preserve | -- | -- | 10.38 | -- | 74.35 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 99.98 | +0.05 | 0.00 | 26.18 | 0.00 | 22.56 | 0.294 |
| Standard NMS (IoU=0.50) | 93.11 | -0.11 | 4.64 | 24.97 | 22.39 | 17.51 | 0.598 |
| DIoU-NMS (IoU=0.50) | 93.63 | -0.04 | 4.21 | 25.08 | 20.88 | 17.85 | 0.534 |
| Soft-NMS (sigma=0.50) | 88.24 | -0.75 | 12.09 | 23.02 | 33.59 | 14.98 | 0.567 |
| Containment-NMS (IoMin=0.50) | 82.08 | -2.53 | 18.37 | 21.37 | 46.55 | 12.06 | 0.425 |
| Threshold Elevation (tau=0.50) | 62.09 | -6.19 | 38.61 | 16.07 | 35.49 | 14.56 | 0.300 |
| Spatial DBSCAN (eps=0.15) | 43.06 | -17.56 | 80.62 | 5.08 | 85.39 | 3.30 | 0.929 |
| SQD-Filter (dist=0.15) | 66.19 | -6.34 | 56.09 | 11.50 | 68.50 | 7.11 | 0.358 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 67.39 | -5.85 | 47.72 | 13.69 | 66.06 | 7.66 | 0.465 |

## Table 5: 2x2 Causal Surgery Factorial Intervention

| Attack | Clean (0,0) | Memory-Only (1,0) | Query-Only (0,1) | Full Attack (1,1) | ME_M (Memory) | ME_Q (Query) | Interaction M×Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQF | 0.01 | 7.31 | 0.01 | 22.38 | 14.84 | 7.53 | 15.06 |
| EQF | 0.01 | 4.16 | 0.01 | 26.41 | 15.28 | 11.12 | 22.25 |
| EQF_Preserve | 0.01 | 1.88 | 0.01 | 14.63 | 8.25 | 6.38 | 12.74 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 22.755 | 5.750 | 18.817 | 35.206 | 43.95 |
| EQF | 19.997 | 3.752 | 17.655 | 26.115 | 50.01 |
| DQF | 16.909 | 0.679 | 16.812 | 18.168 | 59.14 |
