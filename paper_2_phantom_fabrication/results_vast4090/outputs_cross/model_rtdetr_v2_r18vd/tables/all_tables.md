# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 65.59 ± 0.00 | 1.60 ± 0.00 | 0.03 ± 0.00 | 10.89 | 0.00 | 16.19 |
| RT-DETR (Gaussian_Noise) | 59.94 ± 0.20 | 1.88 ± 0.48 | 0.02 ± 0.01 | 10.52 | 28.65 | 16.19 |
| RT-DETR (Untargeted_PGD) | 4.32 ± 0.42 | 24.24 ± 1.87 | 1.72 ± 0.18 | 219.22 | 83.78 | 16.19 |
| RT-DETR (TOG_Fabrication) | 6.75 ± 0.41 | 100.00 ± 0.00 | 52.12 ± 0.42 | 66.22 | 74.48 | 16.19 |
| RT-DETR (Daedalus_Flood) | 7.04 ± 0.50 | 100.00 ± 0.00 | 52.38 ± 0.30 | 66.44 | 74.47 | 16.19 |
| RT-DETR (EQF) | 5.20 ± 0.46 | 100.00 ± 0.00 | 40.95 ± 0.24 | 57.29 | 77.87 | 16.19 |
| RT-DETR (DQF) | 7.47 ± 0.54 | 100.00 ± 0.00 | 31.56 ± 0.24 | 50.95 | 74.10 | 16.19 |
| YOLOv8 (Clean) | 50.27 ± 0.00 | -- | -- | 4.48 | -- | 7.01 |
| YOLOv8 (Targeted_Fabrication) | 5.32 ± 0.31 | 98.00 | 4.94 ± 0.06 | 12.91 | -- | 7.01 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.12 ± 0.29 | 100.00 | 9.71 ± 0.05 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 14.31 ± 0.35 | 99.84 | 13.26 ± 0.06 | 21.31 | -- | 7.01 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 100.00 | +0.00 | 0.00 | 40.95 | 0.00 | 31.43 | 0.276 |
| Standard NMS (IoU=0.50) | 88.58 | -0.28 | 10.45 | 36.67 | 21.92 | 24.64 | 0.618 |
| DIoU-NMS (IoU=0.50) | 89.26 | -0.14 | 9.51 | 37.06 | 20.10 | 25.22 | 0.589 |
| Soft-NMS (sigma=0.50) | 81.18 | -1.14 | 18.97 | 33.19 | 33.05 | 21.13 | 0.622 |
| Containment-NMS (IoMin=0.50) | 74.26 | -3.29 | 30.77 | 28.35 | 46.36 | 16.93 | 0.434 |
| Threshold Elevation (tau=0.50) | 58.62 | -4.30 | 27.72 | 29.60 | 31.80 | 21.53 | 0.282 |
| Spatial DBSCAN (eps=0.15) | 32.95 | -22.94 | 89.51 | 4.30 | 89.10 | 3.44 | 0.943 |
| SQD-Filter (dist=0.15) | 58.25 | -7.30 | 66.57 | 13.69 | 71.14 | 9.11 | 0.348 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 58.55 | -7.38 | 59.88 | 16.43 | 67.09 | 10.39 | 0.470 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 27.173 | 4.671 | 28.056 | 34.385 | 36.80 |
| EQF | 23.333 | 3.286 | 24.634 | 26.107 | 42.86 |
| DQF | 16.602 | 1.017 | 16.332 | 18.330 | 60.23 |
