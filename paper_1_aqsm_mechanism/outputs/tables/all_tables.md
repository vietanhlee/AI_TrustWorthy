# TOÀN BỘ 13 BẢNG BIỂU THỰC NGHIỆM PAPER 1 (N=4,500)

## TABLE1_ABLATION

| AQSM Formulation / Loss Variant | mAP@50 [Rel. Drop] | Top-300 Overlap | Evicted Top-15 Clean Proxy | Dominant Failure Mode |
| --- | --- | --- | --- | --- |
| Clean Baseline (No Attack) | 66.05% [---] | 100.0% | 0.0% | Nominal inference |
| Margin-Ranking Loss only (L_rank) | 4.06% [-93.6%] | 18.6% | 97.1% | Margin-ranking inversion only |
| Foreground Suppression Loss only (L_suppr) | 2.66% [-95.8%] | 17.4% | 98.0% | Foreground confidence suppression only |
| Distal Background Elevation only (L_elev) | 5.00% [-92.1%] | 17.7% | 59.0% | Distal background elevation only |
| L_suppr + L_rank | 3.58% [-94.3%] | 18.8% | 96.6% | Suppression + margin ranking |
| L_suppr + L_elev | 2.06% [-96.8%] | 12.6% | 98.4% | Suppression + distal elevation |
| L_rank + L_elev | 3.04% [-95.2%] | 17.1% | 96.3% | Dual-boundary ranking + elevation |
| Full Tripartite AQSM | 3.84% [-94.2%] | 16.8% | 96.6% | Compound Eviction & Misrouting |


## TABLE2_MAIN_BENCHMARK

| Threat Tier & Condition | mAP@50 [Rel. Drop] | mAP@50:95 [Rel.] | Active Boxes | ASR_obj [CI 95%] | ASR_silence [CI 95%] | ASR_starve [CI 95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal Clean Baseline | 66.05% [Ref.] | 49.50% [Ref.] | 7.98 ± 7.85 | 0.0% [Reference] | 0.0% [Reference] | --- |
| Gaussian Noise (sigma = 16/255) | 62.30% [-5.7%] | 46.42% [-6.2%] | --- | --- | --- | --- |
| Tier C: AQSM (eps = 16/255) | 3.84% [-94.2%] | 2.02% [-95.9%] | 19.62 ± 13.02 | --- | --- | --- |
| Tier B: Query Vanishing (eps = 16/255) | 1.31% [-98.0%] | 0.62% [-98.7%] | 0.76 ± 1.15 | --- | --- | --- |
| Tier B: Standard Task PGD (eps = 16/255) | 0.32% [-99.5%] | 0.09% [-99.8%] | 46.08 ± 19.86 | --- | --- | --- |


## TABLE3_CAUSAL_SURGERY

| Intervention Arm / Factor | AQSM mAP@50 | PGD Vanishing mAP@50 | Standard Task PGD mAP@50 |
| --- | --- | --- | --- |
| Arm A: Clean Baseline | 63.34% (100.0%) | 63.34% (100.0%) | 63.34% (100.0%) |
| Arm B: Full Attack | 3.25% (5.1%) [-60.10 pp] | 0.75% (1.2%) [-62.60 pp] | 0.14% (0.2%) [-63.20 pp] |
| Arm C_full: Adv Mem + Clean Prior | 7.84% (12.4%) [-55.50 pp] | 3.04% (4.8%) [-60.31 pp] | 0.75% (1.2%) [-62.60 pp] |
| Arm C_index: Adv Mem + Clean Idx | 4.13% (6.5%) [-59.22 pp] | 1.10% (1.7%) [-62.25 pp] | 0.21% (0.3%) [-63.13 pp] |
| Arm D_full: Clean Mem + Adv Prior | 26.94% (42.5%) [-36.40 pp] | 38.07% (60.1%) [-25.27 pp] | 25.44% (40.2%) [-37.90 pp] |
| Arm D_index: Clean Mem + Adv Idx | 34.52% (54.5%) [-28.83 pp] | 48.90% (77.2%) [-14.44 pp] | 41.11% (64.9%) [-22.24 pp] |
| ME_M (Memory Main Effect) | -42.77 pp (eta_p^2 = 0.786) | -52.82 pp (eta_p^2 = 0.828) | -61.25 pp (eta_p^2 = 0.879) |
| ME_Q (Query Main Effect) | -26.42 pp (eta_p^2 = 0.690) | -19.42 pp (eta_p^2 = 0.615) | -19.10 pp (eta_p^2 = 0.674) |
| Interaction M x Q | +9.98 pp | +1.02 pp | +12.47 pp |


## TABLE4_ANOVA_DECOMP

| Attack Formulation | Factor | Sum of Squares | df | Mean Square | F-Statistic | Partial eta_p^2 |
| --- | --- | --- | --- | --- | --- | --- |
| AQSM (Probe) | Memory (M) | 8154812.5 | 1 | 8154812.5 | 16365.1 | 0.786 (N/A) |
| AQSM (Probe) | Query Prior (Q) | 3112415.5 | 1 | 3112415.5 | 9904.1 | 0.690 (N/A) |
| AQSM (Probe) | Interaction (M x Q) | 444375.8 | 1 | 444375.8 | 1115.2 | 0.200 (N/A) |
| PGD Vanishing | Memory (M) | 12438405.7 | 1 | 12438405.7 | 21494.8 | 0.828 (N/A) |
| PGD Vanishing | Query Prior (Q) | 1681636.5 | 1 | 1681636.5 | 7129.4 | 0.615 (N/A) |
| PGD Vanishing | Interaction (M x Q) | 4606.5 | 1 | 4606.5 | 15.3 | 0.003 (N/A) |
| Standard Task PGD | Memory (M) | 16723355.6 | 1 | 16723355.6 | 32234.7 | 0.879 (N/A) |
| Standard Task PGD | Query Prior (Q) | 1627091.9 | 1 | 1627091.9 | 9214.2 | 0.674 (N/A) |
| Standard Task PGD | Interaction (M x Q) | 692929.2 | 1 | 692929.2 | 3143.8 | 0.414 (N/A) |


## TABLE5_MEMORY_SCALES

| Condition | Overall Cosine | Per-Scale Cosine (S3/S4/S5) | FG Rel. L2 | BG Rel. L2 | FG/BG Ratio | Cosine Gap (S5 - S4) |
| --- | --- | --- | --- | --- | --- | --- |
| PGD Vanishing (T = 15) | 0.6872 | 0.702 / 0.639 / 0.648 | 0.7745 | 0.7999 | 0.9682 | +0.010 |
| AQSM Probe (T = 15) | 0.6107 | 0.627 / 0.547 / 0.611 | 0.8450 | 0.9174 | 0.9211 | +0.064 |
| Standard Task PGD (T = 15) | 0.6000 | 0.625 / 0.512 / 0.561 | 0.9086 | 0.9704 | 0.9363 | +0.050 |


## TABLE6_QUERY_DYNAMICS

| Condition | Top-300 Overlap | Spearman rho | Kendall tau | Evicted Top-15 Clean Proxy | GT Coverage (Center) | GT Coverage (IoU >= 0.30) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean Baseline | 100.0% [Ref.] | 1.000 | 1.000 | 0.0% | 98.91% | 98.38% |
| PGD Vanishing (T = 15) | 30.33% | 0.427 | 0.297 | 50.59% | 89.90% | 78.36% |
| AQSM Probe (T = 15) | 16.79% | 0.315 | 0.218 | 96.61% | 78.58% | 59.48% |
| Standard Task PGD (T = 15) | 23.27% | 0.370 | 0.256 | 60.95% | 87.23% | 60.15% |


## TABLE7_ATTENTION_TELEMETRY

| Condition | Norm. Attention Entropy | Spatial Sampling Hit Rate (FG) | Reference Drift (Delta p) | Dropoff Ratio | Score Margin |
| --- | --- | --- | --- | --- | --- |
| Clean Baseline | 0.7994 ± 0.0458 | 62.99% | 0.0000 | 36.95 ± 24.93 | 0.8003 ± 0.1268 |
| PGD Vanishing (T = 15) | 0.8329 ± 0.0286 | 48.17% | 0.4313 ± 0.0530 | 17.88 ± 11.52 | 0.3325 ± 0.1704 |
| AQSM Probe (T = 15) | 0.7954 ± 0.0321 | 43.80% | 0.4636 ± 0.0608 | 10.59 ± 7.50 | 0.6803 ± 0.1117 |
| Standard Task PGD (T = 15) | 0.7821 ± 0.0336 | 46.03% | 0.4535 ± 0.0547 | 14.48 ± 8.22 | 0.8531 ± 0.0429 |


## TABLE8_CONTROLLED_MISROUTING

| Condition / Strategy | Seed | mAP@50 (Rel.) | mAP@50:95 | Recall | Slot Disp. (L2) | Hungarian Dist. | Ref FG Hit | GT Obj. Cov. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean Reference Baseline | --- | 63.34% (100.0%) | 46.27% | 78.15% | 0.0000 | 0.0000 | 68.24% | 99.13% |
| Random Reassignment (Mean ± Std) | 5 seeds | 58.27 ± 0.10% (92.0%) | 42.57 ± 0.08% | 74.53 ± 0.10% | 0.5507 | 0.0000 | 68.24% | 99.13% |
| Random Shift (Matched L2, Mean ± Std) | 5 seeds | 29.67 ± 0.29% (46.8%) | 19.38 ± 0.17% | 38.58 ± 0.23% | 0.6282 ± 0.0000 | 0.1912 | 44.94% | 86.17% |
| Decoupled Random Shift (Shift + Perm) | 5 seeds | 29.20 ± 0.10% (46.1%) | 19.35 ± 0.12% | 38.73% | 0.6570 | 0.1912 | 44.94% | 86.17% |
| AQSM Spatial Misrouting | --- | 25.64% (40.5%) | 17.64% | 34.73% | 0.6282 | 0.2304 | 45.66% | 78.51% |


## TABLE9_MATCHED_BUDGET

| Perturb. Budget (eps) | Metric / Telemetry Indicator | Standard Task PGD | AQSM (Encoder Ranking) | PGD Vanishing |
| --- | --- | --- | --- | --- |
| 0.5/255 (0.0020) | COCO mAP@50 (mAP@50:95) | 13.46% (6.55%) | 35.89% (25.13%) | 26.89% (18.62%) |
|  | Relative Drop / Retention | -79.62% (20.4% Ret.) | -45.65% (54.4% Ret.) | -59.29% (40.7% Ret.) |
| 1/255 (0.0039) | COCO mAP@50 (mAP@50:95) | 6.67% (2.48%) | 20.60% (13.57%) | 12.31% (7.92%) |
|  | Relative Drop / Retention | -89.89% (10.1% Ret.) | -68.81% (31.2% Ret.) | -81.37% (18.6% Ret.) |
| 2/255 (0.0078) | COCO mAP@50 (mAP@50:95) | 2.46% (0.93%) | 12.78% (7.75%) | 5.12% (3.40%) |
|  | Relative Drop / Retention | -96.27% (3.7% Ret.) | -80.66% (19.3% Ret.) | -92.24% (7.8% Ret.) |
| 4/255 (0.0157) | COCO mAP@50 (mAP@50:95) | 1.00% (0.29%) | 8.23% (4.69%) | 4.02% (2.44%) |
|  | Relative Drop / Retention | -98.49% (1.5% Ret.) | -87.54% (12.5% Ret.) | -93.92% (6.1% Ret.) |
| 8/255 (0.0314) | COCO mAP@50 (mAP@50:95) | 0.44% (0.09%) | 3.97% (2.23%) | 2.40% (1.57%) |
|  | Relative Drop / Retention | -99.33% (0.7% Ret.) | -93.99% (6.0% Ret.) | -96.37% (3.6% Ret.) |
| 16/255 (0.0627) | COCO mAP@50 (mAP@50:95) | 0.32% (0.09%) | 3.84% (2.02%) | 1.31% (0.62%) |
|  | Relative Drop / Retention | -99.52% (0.5% Ret.) | -94.19% (5.8% Ret.) | -98.02% (2.0% Ret.) |


## TABLE10_LATENCY_SPONGE

| Stage / Operational Condition | Mean ± Std (ms) | P95 (ms) | Throughput (FPS) | Active Boxes (tau >= 0.35) | Share / Latency Delta |
| --- | --- | --- | --- | --- | --- |
| Stage 1: Backbone | 4.751 ± 0.382 | 5.220 | --- | --- | 26.8% of E2E |
| Stage 2: Hybrid Encoder | 6.516 ± 0.446 | 7.213 | --- | --- | 36.8% of E2E |
| Stage 3: Query Selection | 0.605 ± 0.074 | 0.734 | --- | --- | 3.4% of E2E |
| Stage 4: Deformable Decoder | 5.587 ± 0.312 | 5.960 | --- | --- | 31.6% of E2E |
| End-to-End Clean Stage Sum | 17.700 ± 1.102 | 19.332 | 56.50 | --- | 100.0% Reference |
| Condition: Clean Baseline | 17.926 ± 0.619 | 18.903 | 55.78 | 8.40 | Baseline |
| Condition: AQSM Attack (eps=16/255) | 17.908 ± 0.665 | 19.135 | 55.84 | 19.85 | Delta t = -0.018 ms (-0.10%) |
| Condition: Standard Task PGD (eps=16/255) | 17.904 ± 0.668 | 19.135 | 55.85 | 44.05 | Delta t = -0.022 ms (-0.12%) |
| Condition: Proposal-Flooding Sponge | 17.884 ± 0.660 | 19.155 | 55.92 | 164.78 | Delta t = -0.042 ms (-0.23%) |


## TABLE11_DEFENSE_RESULTS

| Evaluated Condition | Detection TPR (%) | Empirical FPR (%) | AUROC | Mean Anomaly Score | Post-Attack mAP@50 (%) |
| --- | --- | --- | --- | --- | --- |
| Clean Test Baseline | --- | 5.13% [Union Bound 21.7%] | --- | 0.5697 | 66.05% |
| Stationary AQSM (eps = 16/255) | 45.89% | 5.13% | 0.8039 | 0.8381 | 3.84% |
| Stationary Standard Task PGD (eps = 16/255) | 65.00% | 5.13% | 0.8985 | 0.9198 | 0.32% |
| Stationary Query Vanishing (eps = 16/255) | 15.51% | 5.13% | 0.7073 | 0.7604 | 1.31% |
| Adaptive Evasion (lambda = 0.2) | 0.60% | --- | Degenerate* | Bypass: 99.40% | 11.10% |
| Adaptive Evasion (lambda = 0.5) | 0.00% | --- | Degenerate* | Bypass: 100.00% | 8.00% |
| Adaptive Evasion (lambda = 1.0) | 0.80% | --- | Degenerate* | Bypass: 99.20% | 10.97% |
| Adaptive Evasion (lambda = 2.0) | 0.00% | --- | Degenerate* | Bypass: 100.00% | 10.46% |


## TABLE12_HARDENING_VALIDATION

| Model Architecture / Evaluated Condition | COCO mAP@50 | COCO mAP@50:95 | Detection Recall | Measured Latency / Note |
| --- | --- | --- | --- | --- |
| Clean: Standard rtdetr_r18vd (300 dynamic) | 63.34% | 46.27% | 85.98% | 3.00 ms (Ref.) |
| Clean: Hardened SQA Prototype (300 dyn. + 30 static) | 63.36% (+0.02 pp) | 46.28% | 86.00% | 3.08 ms (+2.67%) |
| AQSM: Standard rtdetr_r18vd (300 dynamic) | 3.25% (5.1% Ret.) | 1.66% | 17.17% | 3.00 ms |
| AQSM Control 1: Dynamic Top-330 (+30 dynamic queries) | 3.24% (-0.01 pp) | 1.66% | 17.21% | Eviction unmitigated |
| AQSM Control 2: Random-30 Static Queries | 3.27% (+0.02 pp) | 1.68% | 17.15% | Partial spatial retention |
| AQSM Proposed: Uniform Grid-30 SQA Prototype | 3.27% (+0.02 pp) | 1.69% | 17.15% | 3.08 ms (Canvas dispersion) |
| AQSM Adaptive Evasion: White-box Joint Hungarian on SQA | 7.09% (+3.82 pp) | 5.29% | 16.02% | Evasion bypass 88.8% |
| Task PGD: Standard rtdetr_r18vd (300 dynamic) | 0.14% (0.2% Ret.) | 0.03% | 4.77% | 3.00 ms |
| Task PGD: Hardened SQA Prototype (300 dyn. + 30 static) | 0.14% (+0.00 pp) | 0.03% | 4.76% | 3.08 ms (+2.67%) |


## TABLE13_MULTISEED_GENERALIZATION

| Model Architecture | Backbone / Params | Evaluation Seed / Protocol | Clean mAP@50 | AQSM mAP@50 [Rel. Drop] | Delta_Hungarian Set Drift | Anchor FG Hit |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR-R18VD (Multi-Seed) | ResNet-18 (3 dec.) | 5 seeds ($\mu \pm \sigma$) | 63.34% | 2.98 ± 0.19% [-95.30%] | 0.2312 ± 0.0013 | 45.63 ± 0.13% |
