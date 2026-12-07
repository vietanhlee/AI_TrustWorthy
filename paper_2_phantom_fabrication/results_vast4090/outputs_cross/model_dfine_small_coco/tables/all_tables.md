# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 64.93 ± 0.00 | 1.60 ± 0.00 | 0.03 ± 0.00 | 11.07 | 0.00 | 22.72 |
| RT-DETR (Gaussian_Noise) | 60.37 ± 0.38 | 1.48 ± 0.33 | 0.04 ± 0.01 | 10.50 | 27.86 | 22.72 |
| RT-DETR (Untargeted_PGD) | 6.18 ± 0.40 | 17.00 ± 1.71 | 2.10 ± 0.36 | 173.61 | 78.15 | 22.72 |
| RT-DETR (TOG_Fabrication) | 6.19 ± 0.35 | 100.00 ± 0.00 | 50.67 ± 0.25 | 59.91 | 71.98 | 22.72 |
| RT-DETR (Daedalus_Flood) | 5.67 ± 0.65 | 100.00 ± 0.00 | 50.67 ± 0.23 | 59.91 | 72.15 | 22.72 |
| RT-DETR (EQF) | 5.15 ± 0.24 | 100.00 ± 0.00 | 34.33 ± 0.24 | 42.91 | 74.96 | 22.72 |
| RT-DETR (DQF) | 6.50 ± 0.63 | 99.92 ± 0.11 | 30.42 ± 0.17 | 42.50 | 71.63 | 22.72 |
| YOLOv8 (Clean) | 50.27 ± 0.00 | -- | -- | 4.48 | -- | 6.54 |
| YOLOv8 (Targeted_Fabrication) | 5.39 ± 0.28 | 97.92 | 4.93 ± 0.08 | 12.88 | -- | 6.54 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.05 ± 0.29 | 100.00 | 9.74 ± 0.05 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 14.44 ± 0.47 | 99.84 | 13.28 ± 0.07 | 21.31 | -- | 6.54 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 100.00 | +0.00 | 0.00 | 34.33 | 0.00 | 30.39 | 0.288 |
| Standard NMS (IoU=0.50) | 86.90 | -0.01 | 14.26 | 29.44 | 27.80 | 21.96 | 0.629 |
| DIoU-NMS (IoU=0.50) | 87.71 | -0.02 | 13.00 | 29.87 | 25.86 | 22.55 | 0.604 |
| Soft-NMS (sigma=0.50) | 79.69 | -0.80 | 26.06 | 25.38 | 39.92 | 18.27 | 0.640 |
| Containment-NMS (IoMin=0.50) | 72.71 | -3.62 | 36.34 | 21.86 | 52.46 | 14.46 | 0.446 |
| Threshold Elevation (tau=0.50) | 57.28 | -4.22 | 41.85 | 19.96 | 36.10 | 19.44 | 0.294 |
| Spatial DBSCAN (eps=0.15) | 32.09 | -23.63 | 85.04 | 5.13 | 87.13 | 3.91 | 0.977 |
| SQD-Filter (dist=0.15) | 56.83 | -8.35 | 64.52 | 12.18 | 71.23 | 8.75 | 0.361 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 57.16 | -7.81 | 59.35 | 13.95 | 69.60 | 9.25 | 0.482 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 37.879 | 6.569 | 40.400 | 43.027 | 26.40 |
| EQF | 27.246 | 1.995 | 27.724 | 29.463 | 36.70 |
| DQF | 23.401 | 0.854 | 23.111 | 24.964 | 42.73 |
