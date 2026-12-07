# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)

## Table 1: Multi-Seed Benchmark & Architecture Comparison

| Detector / Condition | mAP@50 (%) | ASR (%) | Phantoms / Img | Active Boxes | Displacement (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR (Clean) | 72.83 ± 0.00 | 1.40 ± 0.00 | 0.02 ± 0.00 | 11.17 | 0.00 | 26.40 |
| RT-DETR (Gaussian_Noise) | 69.71 ± 0.31 | 1.88 ± 0.23 | 0.03 ± 0.01 | 10.83 | 26.63 | 26.40 |
| RT-DETR (Untargeted_PGD) | 6.70 ± 0.67 | 19.08 ± 1.48 | 1.39 ± 0.18 | 174.02 | 72.66 | 26.40 |
| RT-DETR (TOG_Fabrication) | 11.72 ± 0.48 | 99.96 ± 0.09 | 49.92 ± 0.26 | 69.11 | 64.93 | 26.40 |
| RT-DETR (Daedalus_Flood) | 11.67 ± 0.99 | 99.96 ± 0.09 | 49.85 ± 0.35 | 68.94 | 64.94 | 26.40 |
| RT-DETR (EQF) | 11.71 ± 0.47 | 99.84 ± 0.17 | 29.63 ± 0.42 | 49.23 | 67.87 | 26.40 |
| RT-DETR (DQF) | 13.38 ± 0.34 | 99.84 ± 0.26 | 25.22 ± 0.32 | 48.01 | 63.75 | 26.40 |
| YOLOv8 (Clean) | 50.27 ± 0.00 | -- | -- | 4.48 | -- | 6.84 |
| YOLOv8 (Targeted_Fabrication) | 5.41 ± 0.34 | 97.76 | 4.92 ± 0.07 | 12.91 | -- | 6.84 |
| YOLOv8 (Targeted_Dispersed_TOG) | 4.07 ± 0.30 | 100.00 | 9.72 ± 0.06 | -- | -- | -- |
| YOLOv8 (Targeted_Daedalus) | 14.38 ± 0.46 | 99.84 | 13.27 ± 0.07 | 21.33 | -- | 6.84 |

## Table 4: Post-Processing Mitigation Defenses

| Defense Mechanism | Clean Retention (%) | Clean mAP50 Shift (pp) | EQF Rejection (%) | EQF Surviving | DQF Rejection (%) | DQF Surviving | Filter Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Defense (Raw Model) | 100.00 | +0.00 | 0.00 | 29.63 | 0.00 | 25.20 | 0.285 |
| Standard NMS (IoU=0.50) | 88.65 | -0.60 | 20.82 | 23.46 | 24.78 | 18.97 | 0.628 |
| DIoU-NMS (IoU=0.50) | 89.67 | -0.53 | 18.78 | 24.06 | 22.66 | 19.51 | 0.605 |
| Soft-NMS (sigma=0.50) | 81.83 | -1.70 | 38.88 | 18.11 | 38.93 | 15.40 | 0.637 |
| Containment-NMS (IoMin=0.50) | 74.03 | -5.29 | 47.37 | 15.59 | 53.88 | 11.63 | 0.445 |
| Threshold Elevation (tau=0.50) | 60.41 | -4.65 | 57.17 | 12.69 | 36.63 | 15.98 | 0.291 |
| Spatial DBSCAN (eps=0.15) | 31.73 | -27.95 | 91.46 | 2.53 | 93.07 | 1.75 | 0.959 |
| SQD-Filter (dist=0.15) | 56.61 | -10.91 | 72.94 | 8.02 | 76.49 | 5.93 | 0.359 |
| Hybrid SQD+Containment (d=0.12, IoMin=0.65) | 56.67 | -10.61 | 70.08 | 8.87 | 74.97 | 6.31 | 0.475 |

## Table 6: RT-DETR Latency Profile

| Condition | Mean (ms) | SD (ms) | Median (ms) | P95 (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| Clean | 36.788 | 8.936 | 34.382 | 47.732 | 27.18 |
| EQF | 27.364 | 1.908 | 26.996 | 30.119 | 36.54 |
| DQF | 26.409 | 1.331 | 25.920 | 28.872 | 37.87 |
