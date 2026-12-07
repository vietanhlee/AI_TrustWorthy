# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 62.28 ± 0.00 | 0.25 ± 0.00 | 0.00 ± 0.00 | 7.18 | 0.00 | 23.80 |
| RT-DETR (Gaussian_Noise) | 57.09 ± 0.82 | 0.50 ± 0.25 | 0.01 ± 0.00 | 6.82 | 24.89 | 23.80 |
| RT-DETR (Untargeted_PGD) | 4.42 ± 0.75 | 22.33 ± 1.13 | 1.53 ± 0.26 | 131.86 | 77.65 | 23.80 |
| RT-DETR (TOG_Fabrication) | 5.53 ± 0.18 | 100.00 ± 0.00 | 42.54 ± 0.11 | 54.86 | 68.02 | 23.80 |
| RT-DETR (Daedalus_Flood) | 6.23 ± 0.56 | 100.00 ± 0.00 | 42.48 ± 0.45 | 54.80 | 68.08 | 23.80 |
| RT-DETR (EQF) | 3.64 ± 0.42 | 99.92 ± 0.14 | 25.76 ± 0.10 | 33.05 | 70.01 | 23.80 |
| RT-DETR (DQF) | 6.40 ± 0.39 | 99.92 ± 0.14 | 21.80 ± 0.04 | 34.59 | 65.64 | 23.80 |
| YOLOv8 (Clean) | 51.21 ± 0.00 | -- | -- | 4.39 | -- | 10.68 |
| YOLOv8 (Targeted_Fabrication) | 6.93 ± 0.55 | 93.92 | 3.38 ± 0.02 | 10.31 | -- | 10.68 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.55 ± 0.26 | 99.92 | 8.13 ± 0.04 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 14.87 ± 0.92 | 98.25 | 9.62 ± 0.10 | 16.45 | -- | 10.68 |

## Table 2: Sensitivity & Dose-Response Sweeps

| Sweep Type | Setting | Attack | mAP@50 (%) | ASR (%) | Phantoms / Img | Total Phantoms | Displacement (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PGD Steps (T) | steps_2 | EQF | -- | -- | 3.53 | -- | 55.84 |
| PGD Steps (T) | steps_2 | DQF | -- | -- | 3.19 | -- | 53.27 |
| PGD Steps (T) | steps_4 | EQF | -- | -- | 11.13 | -- | 63.17 |
| PGD Steps (T) | steps_4 | DQF | -- | -- | 10.94 | -- | 59.38 |
| PGD Steps (T) | steps_8 | EQF | -- | -- | 22.50 | -- | 68.60 |
| PGD Steps (T) | steps_8 | DQF | -- | -- | 19.58 | -- | 64.31 |
| PGD Steps (T) | steps_15 | EQF | -- | -- | 32.55 | -- | 71.03 |
| PGD Steps (T) | steps_15 | DQF | -- | -- | 25.02 | -- | 67.08 |
| PGD Steps (T) | steps_30 | EQF | -- | -- | 41.47 | -- | 73.39 |
| PGD Steps (T) | steps_30 | DQF | -- | -- | 29.48 | -- | 71.37 |
| Dose-Response (K_bg) | k_5 | EQF | -- | -- | 5.28 | -- | 63.69 |
| Dose-Response (K_bg) | k_5 | EQF_Preserve | -- | -- | 3.96 | -- | 57.21 |
| Dose-Response (K_bg) | k_10 | EQF | -- | -- | 9.15 | -- | 64.71 |
| Dose-Response (K_bg) | k_10 | EQF_Preserve | -- | -- | 6.28 | -- | 59.20 |
| Dose-Response (K_bg) | k_25 | EQF | -- | -- | 16.55 | -- | 66.94 |
| Dose-Response (K_bg) | k_25 | EQF_Preserve | -- | -- | 9.83 | -- | 61.50 |
| Dose-Response (K_bg) | k_50 | EQF | -- | -- | 21.86 | -- | 68.16 |
| Dose-Response (K_bg) | k_50 | EQF_Preserve | -- | -- | 11.71 | -- | 64.29 |
| Dose-Response (K_bg) | k_100 | EQF | -- | -- | 22.83 | -- | 70.50 |
| Dose-Response (K_bg) | k_100 | EQF_Preserve | -- | -- | 11.64 | -- | 69.10 |
| Dose-Response (K_bg) | k_200 | EQF | -- | -- | 16.41 | -- | 74.57 |
| Dose-Response (K_bg) | k_200 | EQF_Preserve | -- | -- | 10.29 | -- | 73.71 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 100.00 | +0.00 | 0.00 | 25.76 | 0.00 | 21.80 | 0.598 |
| Standard NMS (IoU=0.50) | 93.60 | -0.06 | 4.59 | 24.57 | 21.95 | 17.02 | 1.036 |
| DIoU-NMS (IoU=0.50) | 93.91 | +0.01 | 4.19 | 24.68 | 20.54 | 17.32 | 0.830 |
| Soft-NMS (sigma=0.50) | 88.48 | -0.68 | 12.09 | 22.64 | 33.01 | 14.60 | 0.922 |
| Containment-NMS (IoMin=0.50) | 83.08 | -2.01 | 18.30 | 21.04 | 45.60 | 11.86 | 0.779 |
| Threshold Elevation (tau=0.50) | 62.27 | -6.20 | 39.12 | 15.68 | 34.73 | 14.23 | 0.604 |
| Spatial DBSCAN (eps=0.15) | 45.95 | -17.14 | 79.87 | 5.18 | 84.02 | 3.48 | 1.837 |
| SQD-Filter (dist=0.15) | 69.30 | -5.04 | 55.53 | 11.45 | 67.33 | 7.12 | 0.702 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 70.10 | -4.55 | 47.36 | 13.56 | 64.92 | 7.65 | 0.770 |

## Table 5: 2x2 Causal Surgery Factorial Intervention

| Attack | Clean (0,0) | Memory-Only (1,0) | Query-Only (0,1) | Full Attack (1,1) | ME_M (Memory) | ME_Q (Query) | Interaction M×Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQF | 0.01 | 7.36 | 0.01 | 22.48 | 14.91 | 7.56 | 15.12 |
| EQF | 0.01 | 4.22 | 0.00 | 26.20 | 15.21 | 10.98 | 21.98 |
| EQF_Preserve | 0.01 | 2.04 | 0.01 | 15.18 | 8.60 | 6.57 | 13.14 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 27.256 | 2.547 | 26.404 | 32.208 | 36.69 |
| EQF | 26.810 | 2.004 | 26.062 | 30.356 | 37.30 |
| DQF | 26.415 | 1.890 | 25.765 | 31.422 | 37.86 |
