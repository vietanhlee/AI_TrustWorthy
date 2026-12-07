# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 65.03 ± 0.00 | 0.90 ± 0.00 | 0.01 ± 0.00 | 8.40 | 0.00 | 25.78 |
| RT-DETR (Gaussian_Noise) | 60.97 ± 0.39 | 1.03 ± 0.10 | 0.02 ± 0.00 | 8.03 | 27.27 | 25.78 |
| RT-DETR (Untargeted_PGD) | 7.28 ± 0.34 | 21.14 ± 0.88 | 1.03 ± 0.07 | 95.36 | 69.39 | 25.78 |
| RT-DETR (TOG_Fabrication) | 7.35 ± 0.25 | 99.97 ± 0.03 | 31.12 ± 0.07 | 43.22 | 63.58 | 25.78 |
| RT-DETR (Daedalus_Flood) | 7.47 ± 0.12 | 99.97 ± 0.03 | 31.04 ± 0.03 | 43.14 | 63.48 | 25.78 |
| RT-DETR (EQF) | 8.39 ± 0.35 | 99.78 ± 0.11 | 19.52 ± 0.07 | 30.21 | 63.34 | 25.78 |
| RT-DETR (DQF) | 8.74 ± 0.41 | 99.63 ± 0.16 | 16.98 ± 0.11 | 30.78 | 62.73 | 25.78 |
| YOLOv8 (Clean) | 45.34 ± 0.00 | -- | -- | 4.68 | -- | 6.89 |
| YOLOv8 (Targeted_Fabrication) | 5.87 ± 0.33 | 93.08 | 3.40 ± 0.02 | 10.59 | -- | 6.89 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.51 ± 0.22 | 99.85 | 8.27 ± 0.03 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 14.66 ± 0.16 | 98.57 | 9.93 ± 0.06 | 17.30 | -- | 6.89 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 99.97 | -0.00 | 0.00 | 19.52 | 0.00 | 16.98 | 0.293 |
| Standard NMS (IoU=0.50) | 94.50 | -0.49 | 8.60 | 17.84 | 13.13 | 14.75 | 0.599 |
| DIoU-NMS (IoU=0.50) | 94.97 | -0.45 | 7.70 | 18.01 | 11.90 | 14.96 | 0.547 |
| Soft-NMS (sigma=0.50) | 89.72 | -1.28 | 18.59 | 15.89 | 23.50 | 12.99 | 0.576 |
| Containment-NMS (IoMin=0.50) | 82.61 | -3.54 | 25.07 | 14.63 | 35.37 | 10.97 | 0.428 |
| Threshold Elevation (tau=0.50) | 66.80 | -5.65 | 45.35 | 10.67 | 32.98 | 11.38 | 0.299 |
| Spatial DBSCAN (eps=0.15) | 40.35 | -22.40 | 81.84 | 3.54 | 85.88 | 2.40 | 0.938 |
| SQD-Filter (dist=0.15) | 64.86 | -8.85 | 59.95 | 7.82 | 66.33 | 5.72 | 0.356 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 65.91 | -8.15 | 55.72 | 8.64 | 63.34 | 6.23 | 0.465 |

## Table 5: 2x2 Causal Surgery Factorial Intervention

| Attack | Clean (0,0) | Memory-Only (1,0) | Query-Only (0,1) | Full Attack (1,1) | ME_M (Memory) | ME_Q (Query) | Interaction M×Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQF | 0.01 | 7.37 | 0.01 | 16.79 | 12.07 | 4.71 | 9.42 |
| EQF | 0.01 | 7.00 | 0.01 | 19.39 | 13.19 | 6.19 | 12.39 |
| EQF_Preserve | 0.01 | 2.78 | 0.01 | 10.99 | 6.88 | 4.11 | 8.21 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 36.189 | 8.114 | 33.377 | 45.771 | 27.63 |
| EQF | 27.754 | 1.639 | 27.842 | 30.228 | 36.03 |
| DQF | 26.513 | 1.929 | 25.872 | 28.537 | 37.72 |
