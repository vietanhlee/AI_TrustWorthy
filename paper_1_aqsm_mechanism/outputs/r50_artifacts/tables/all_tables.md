# TOÀN BỘ 13 BẢNG BIỂU THỰC NGHIỆM PAPER 1 (N=4,500)

## TABLE1_ABLATION

| AQSM Formulation / Loss Variant | mAP@50 [Rel. Drop] | Top-300 Overlap | Evicted Top-15 Clean Proxy | Dominant Failure Mode |
| --- | --- | --- | --- | --- |
| Clean Baseline (No Attack) | 72.34% [---] | 100.0% | 0.0% | Nominal inference |
| Margin-Ranking Loss only (L_rank) | 7.75% [-89.0%] | 22.1% | 92.2% | Margin-ranking inversion only |
| Foreground Suppression Loss only (L_suppr) | 4.88% [-93.1%] | 20.5% | 93.4% | Foreground confidence suppression only |
| Distal Background Elevation only (L_elev) | 16.64% [-76.5%] | 23.9% | 45.7% | Distal background elevation only |
| L_suppr + L_rank | 7.38% [-89.6%] | 22.2% | 92.0% | Suppression + margin ranking |
| L_suppr + L_elev | 5.51% [-92.2%] | 17.5% | 92.8% | Suppression + distal elevation |
| L_rank + L_elev | 6.95% [-90.2%] | 21.7% | 91.5% | Dual-boundary ranking + elevation |
| Full Tripartite AQSM | 9.28% [-87.2%] | 21.5% | 91.6% | Compound Eviction & Misrouting |


## TABLE2_MAIN_BENCHMARK

| Threat Tier & Condition | mAP@50 [Rel. Drop] | mAP@50:95 [Rel.] | Active Boxes | ASR_obj [CI 95%] | ASR_silence [CI 95%] | ASR_starve [CI 95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal Clean Baseline | 72.34% [Ref.] | 55.48% [Ref.] | 8.52 ± 8.57 | 0.0% [Reference] | 0.0% [Reference] | --- |
| Gaussian Noise (sigma = 16/255) | 69.61% [-3.8%] | 52.43% [-5.5%] | --- | --- | --- | --- |
| Tier C: AQSM (eps = 16/255) | 9.28% [-87.2%] | 5.18% [-90.7%] | 14.47 ± 10.36 | --- | --- | --- |
| Tier B: Query Vanishing (eps = 16/255) | 4.08% [-94.4%] | 1.96% [-96.5%] | 1.33 ± 1.43 | --- | --- | --- |
| Tier B: Standard Task PGD (eps = 16/255) | 2.34% [-96.8%] | 0.66% [-98.8%] | 35.28 ± 14.76 | --- | --- | --- |


## TABLE3_CAUSAL_SURGERY

| Intervention Arm / Factor | AQSM mAP@50 | PGD Vanishing mAP@50 | Standard Task PGD mAP@50 |
| --- | --- | --- | --- |
| Arm A: Clean Baseline | 70.80% (100.0%) | 70.80% (100.0%) | 70.80% (100.0%) |
| Arm B: Full Attack | 6.49% (9.2%) [-64.32 pp] | 2.78% (3.9%) [-68.02 pp] | 1.34% (1.9%) [-69.47 pp] |
| Arm C_full: Adv Mem + Clean Prior | 10.18% (14.4%) [-60.62 pp] | 4.73% (6.7%) [-66.07 pp] | 2.54% (3.6%) [-68.27 pp] |
| Arm C_index: Adv Mem + Clean Idx | 7.36% (10.4%) [-63.45 pp] | 3.30% (4.7%) [-67.50 pp] | 1.50% (2.1%) [-69.30 pp] |
| Arm D_full: Clean Mem + Adv Prior | 38.44% (54.3%) [-32.37 pp] | 51.43% (72.6%) [-19.37 pp] | 42.95% (60.7%) [-27.85 pp] |
| Arm D_index: Clean Mem + Adv Idx | 49.38% (69.7%) [-21.42 pp] | 61.47% (86.8%) [-9.34 pp] | 57.82% (81.7%) [-12.98 pp] |
| ME_M (Memory Main Effect) | -43.96 pp (eta_p^2 = 0.765) | -55.31 pp (eta_p^2 = 0.817) | -63.64 pp (eta_p^2 = 0.872) |
| ME_Q (Query Main Effect) | -20.01 pp (eta_p^2 = 0.619) | -11.83 pp (eta_p^2 = 0.472) | -12.81 pp (eta_p^2 = 0.549) |
| Interaction M x Q | +9.89 pp | +2.88 pp | +7.22 pp |


## TABLE4_ANOVA_DECOMP

| Attack Formulation | Factor | Sum of Squares | df | Mean Square | F-Statistic | Partial eta_p^2 |
| --- | --- | --- | --- | --- | --- | --- |
| AQSM (Probe) | Memory (M) | 8615608.7 | 1 | 8615608.7 | 14513.4 | 0.765 (N/A) |
| AQSM (Probe) | Query Prior (Q) | 1784687.0 | 1 | 1784687.0 | 7254.1 | 0.619 (N/A) |
| AQSM (Probe) | Interaction (M x Q) | 436240.4 | 1 | 436240.4 | 1488.9 | 0.250 (N/A) |
| PGD Vanishing | Memory (M) | 13637155.0 | 1 | 13637155.0 | 19920.9 | 0.817 (N/A) |
| PGD Vanishing | Query Prior (Q) | 623638.6 | 1 | 623638.6 | 3982.2 | 0.472 (N/A) |
| PGD Vanishing | Interaction (M x Q) | 37060.6 | 1 | 37060.6 | 213.0 | 0.046 (N/A) |
| Standard Task PGD | Memory (M) | 18053439.2 | 1 | 18053439.2 | 30248.3 | 0.872 (N/A) |
| Standard Task PGD | Query Prior (Q) | 732110.1 | 1 | 732110.1 | 5421.3 | 0.549 (N/A) |
| Standard Task PGD | Interaction (M x Q) | 232250.0 | 1 | 232250.0 | 1334.6 | 0.230 (N/A) |


## TABLE5_MEMORY_SCALES

| Condition | Overall Cosine | Per-Scale Cosine (S3/S4/S5) | FG Rel. L2 | BG Rel. L2 | FG/BG Ratio | Cosine Gap (S5 - S4) |
| --- | --- | --- | --- | --- | --- | --- |
| PGD Vanishing (T = 15) | 0.7124 | 0.714 / 0.720 / 0.651 | 0.7460 | 0.7468 | 0.9989 | -0.069 |
| AQSM Probe (T = 15) | 0.6702 | 0.674 / 0.664 / 0.627 | 0.7751 | 0.8227 | 0.9421 | -0.038 |
| Standard Task PGD (T = 15) | 0.6538 | 0.666 / 0.623 / 0.582 | 0.8335 | 0.8667 | 0.9617 | -0.041 |


## TABLE6_QUERY_DYNAMICS

| Condition | Top-300 Overlap | Spearman rho | Kendall tau | Evicted Top-15 Clean Proxy | GT Coverage (Center) | GT Coverage (IoU >= 0.30) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean Baseline | 100.0% [Ref.] | 1.000 | 1.000 | 0.0% | 98.83% | 98.81% |
| PGD Vanishing (T = 15) | 32.37% | 0.583 | 0.416 | 43.53% | 92.15% | 81.78% |
| AQSM Probe (T = 15) | 21.47% | 0.573 | 0.408 | 91.63% | 79.55% | 64.33% |
| Standard Task PGD (T = 15) | 29.59% | 0.615 | 0.444 | 48.64% | 90.01% | 74.14% |


## TABLE7_ATTENTION_TELEMETRY

| Condition | Norm. Attention Entropy | Spatial Sampling Hit Rate (FG) | Reference Drift (Delta p) | Dropoff Ratio | Score Margin |
| --- | --- | --- | --- | --- | --- |
| Clean Baseline | 0.8132 ± 0.0398 | 62.13% | 0.0000 | 49.39 ± 31.42 | 0.8465 ± 0.1046 |
| PGD Vanishing (T = 15) | 0.8310 ± 0.0286 | 51.56% | 0.4181 ± 0.0518 | 26.84 ± 18.03 | 0.4141 ± 0.2125 |
| AQSM Probe (T = 15) | 0.8092 ± 0.0285 | 45.56% | 0.4512 ± 0.0675 | 17.83 ± 11.51 | 0.7267 ± 0.1262 |
| Standard Task PGD (T = 15) | 0.8037 ± 0.0279 | 48.48% | 0.4385 ± 0.0560 | 20.05 ± 10.10 | 0.8844 ± 0.0345 |


## TABLE8_CONTROLLED_MISROUTING

| Condition / Strategy | Seed | mAP@50 (Rel.) | mAP@50:95 | Recall | Slot Disp. (L2) | Hungarian Dist. | Ref FG Hit | GT Obj. Cov. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean Reference Baseline | --- | 70.80% (100.0%) | 52.89% | 82.70% | 0.0000 | 0.0000 | 69.44% | 99.37% |
| Random Reassignment (Mean ± Std) | 5 seeds | 69.89 ± 0.02% (98.7%) | 52.25 ± 0.03% | 82.00 ± 0.07% | 0.5461 | 0.0000 | 69.44% | 99.37% |
| Random Shift (Matched L2, Mean ± Std) | 5 seeds | 43.50 ± 0.21% (61.4%) | 30.90 ± 0.18% | 53.30 ± 0.17% | 0.6250 ± 0.0000 | 0.1893 | 45.93% | 86.71% |
| Decoupled Random Shift (Shift + Perm) | 5 seeds | 43.89 ± 0.20% (62.0%) | 31.25 ± 0.20% | 53.53% | 0.6581 | 0.1893 | 45.93% | 86.71% |
| AQSM Spatial Misrouting | --- | 38.39% (54.2%) | 28.11% | 49.88% | 0.6250 | 0.2276 | 48.36% | 79.93% |


## TABLE9_MATCHED_BUDGET

| Perturb. Budget (eps) | Metric / Telemetry Indicator | Standard Task PGD | AQSM (Encoder Ranking) | PGD Vanishing |
| --- | --- | --- | --- | --- |
| 0.5/255 (0.0020) | COCO mAP@50 (mAP@50:95) | 20.58% (10.90%) | 45.90% (32.46%) | 37.81% (26.58%) |
|  | Relative Drop / Retention | -71.55% (28.5% Ret.) | -36.55% (63.5% Ret.) | -47.74% (52.3% Ret.) |
| 1/255 (0.0039) | COCO mAP@50 (mAP@50:95) | 2.34% (0.66%) | 9.28% (5.18%) | 4.08% (1.96%) |
|  | Relative Drop / Retention | -96.76% (3.2% Ret.) | -87.18% (12.8% Ret.) | -94.36% (5.6% Ret.) |
| 2/255 (0.0078) | COCO mAP@50 (mAP@50:95) | 9.32% (3.56%) | 23.03% (15.17%) | 12.18% (7.44%) |
|  | Relative Drop / Retention | -87.12% (12.9% Ret.) | -68.16% (31.8% Ret.) | -83.16% (16.8% Ret.) |
| 4/255 (0.0157) | COCO mAP@50 (mAP@50:95) | 5.60% (1.75%) | 18.77% (11.66%) | 7.72% (4.40%) |
|  | Relative Drop / Retention | -92.26% (7.7% Ret.) | -74.05% (26.0% Ret.) | -89.33% (10.7% Ret.) |
| 8/255 (0.0314) | COCO mAP@50 (mAP@50:95) | 2.99% (0.99%) | 10.90% (6.27%) | 6.99% (4.15%) |
|  | Relative Drop / Retention | -95.86% (4.1% Ret.) | -84.94% (15.1% Ret.) | -90.34% (9.7% Ret.) |
| 16/255 (0.0627) | COCO mAP@50 (mAP@50:95) | 2.34% (0.66%) | 9.28% (5.18%) | 4.08% (1.96%) |
|  | Relative Drop / Retention | -96.76% (3.2% Ret.) | -87.18% (12.8% Ret.) | -94.36% (5.6% Ret.) |


## TABLE10_LATENCY_SPONGE

| Stage / Operational Condition | Mean ± Std (ms) | P95 (ms) | Throughput (FPS) | Active Boxes (tau >= 0.35) | Share / Latency Delta |
| --- | --- | --- | --- | --- | --- |
| Stage 1: Backbone | 10.111 ± 0.484 | 10.745 | --- | --- | 36.4% of E2E |
| Stage 2: Hybrid Encoder | 6.124 ± 0.575 | 6.625 | --- | --- | 22.0% of E2E |
| Stage 3: Query Selection | 0.574 ± 0.054 | 0.646 | --- | --- | 2.1% of E2E |
| Stage 4: Deformable Decoder | 10.770 ± 0.406 | 11.114 | --- | --- | 38.7% of E2E |
| End-to-End Clean Stage Sum | 27.816 ± 1.305 | 29.368 | 35.95 | --- | 100.0% Reference |
| Condition: Clean Baseline | 25.860 ± 0.073 | 25.995 | 38.67 | 8.34 | Baseline |
| Condition: AQSM Attack (eps=16/255) | 25.855 ± 0.065 | 25.974 | 38.68 | 14.09 | Delta t = -0.005 ms (-0.02%) |
| Condition: Standard Task PGD (eps=16/255) | 25.846 ± 0.073 | 25.961 | 38.69 | 36.92 | Delta t = -0.014 ms (-0.05%) |
| Condition: Proposal-Flooding Sponge | 25.855 ± 0.058 | 25.966 | 38.68 | 124.74 | Delta t = -0.005 ms (-0.02%) |


## TABLE11_DEFENSE_RESULTS

| Evaluated Condition | Detection TPR (%) | Empirical FPR (%) | AUROC | Mean Anomaly Score | Post-Attack mAP@50 (%) |
| --- | --- | --- | --- | --- | --- |
| Clean Test Baseline | --- | 4.38% [Union Bound 21.9%] | --- | 0.5711 | 72.34% |
| Stationary AQSM (eps = 16/255) | 24.29% | 4.38% | 0.6916 | 0.7418 | 9.28% |
| Stationary Standard Task PGD (eps = 16/255) | 37.69% | 4.38% | 0.8430 | 0.8714 | 2.34% |
| Stationary Query Vanishing (eps = 16/255) | 10.47% | 4.38% | 0.6594 | 0.7194 | 4.08% |
| Adaptive Evasion (lambda = 0.2) | 0.20% | --- | Degenerate* | Bypass: 99.80% | 17.89% |
| Adaptive Evasion (lambda = 0.5) | 0.00% | --- | Degenerate* | Bypass: 100.00% | 21.77% |
| Adaptive Evasion (lambda = 1.0) | 0.20% | --- | Degenerate* | Bypass: 99.80% | 19.66% |
| Adaptive Evasion (lambda = 2.0) | 0.00% | --- | Degenerate* | Bypass: 100.00% | 21.29% |


## TABLE12_HARDENING_VALIDATION

| Model Architecture / Evaluated Condition | COCO mAP@50 | COCO mAP@50:95 | Detection Recall | Measured Latency / Note |
| --- | --- | --- | --- | --- |
| Clean: Standard rtdetr_r50vd (300 dynamic) | 70.80% | 52.89% | 89.68% | 6.95 ms (Ref.) |
| Clean: Hardened SQA Prototype (300 dyn. + 30 static) | 70.78% (-0.02 pp) | 52.85% | 89.68% | 7.08 ms (+1.87%) |
| AQSM: Standard rtdetr_r50vd (300 dynamic) | 6.49% (9.2% Ret.) | 3.48% | 23.46% | 6.95 ms |
| AQSM Control 1: Dynamic Top-330 (+30 dynamic queries) | 6.50% (+0.01 pp) | 3.50% | 23.57% | Eviction unmitigated |
| AQSM Control 2: Random-30 Static Queries | 6.54% (+0.05 pp) | 3.55% | 23.51% | Partial spatial retention |
| AQSM Proposed: Uniform Grid-30 SQA Prototype | 6.53% (+0.04 pp) | 3.54% | 23.52% | 7.08 ms (Canvas dispersion) |
| AQSM Adaptive Evasion: White-box Joint Hungarian on SQA | 9.88% (+3.35 pp) | 5.99% | 17.68% | Evasion bypass 86.0% |
| Task PGD: Standard rtdetr_r50vd (300 dynamic) | 1.34% (1.9% Ret.) | 0.35% | 12.35% | 6.95 ms |
| Task PGD: Hardened SQA Prototype (300 dyn. + 30 static) | 1.37% (+0.03 pp) | 0.36% | 12.40% | 7.08 ms (+1.87%) |


## TABLE13_MULTISEED_GENERALIZATION

| Model Architecture | Backbone / Params | Evaluation Seed / Protocol | Clean mAP@50 | AQSM mAP@50 [Rel. Drop] | Delta_Hungarian Set Drift | Anchor FG Hit |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR-R50VD (Deep) (Multi-Seed) | ResNet-50 (6 dec.) | 5 seeds ($\mu \pm \sigma$) | 70.80% | 6.65 ± 0.11% [-90.61%] | 0.2280 ± 0.0006 | 48.46 ± 0.28% |
