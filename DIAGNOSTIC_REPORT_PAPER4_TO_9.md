# Báo cáo Chẩn đoán Thực nghiệm trên Server GPU (Paper 4 – Paper 9)

- **Server thực nghiệm**: `NVIDIA GeForce RTX 4090` (24.5 GiB VRAM), `131 GiB RAM` (`130 GiB` trống)
- **Thư mục cách ly trên server**: `/root/advanced`
- **Thư mục output 16 mẫu**: `/root/advanced/diag_out_16/`
- **Chế độ chạy**: Tiny-offline trên GPU (`--device cuda --tiny-offline --cohort-size 16 --pgd-steps 5` cho P6–P8; `--num-samples 16` cho P9)

---

## 1. Paper 4 & Paper 5 (`paper_4_clip_siglip_paradox`, `paper_5_grounding_dino_security`)
- **Trạng thái kiểm thử trên server**: `62/62 PASSED` (`51.35s`).
- **Đánh giá khả thi**: Toàn bộ adapter (`CLIP`, `SigLIP`, `SigLIP 2`, `ALIGN`, `BLIP`, `Grounding DINO`, `OWLv2`, `RT-DETR`), `2x2 Causal Surgery`, `FPR-matched calibration` và `RQ3 Frozen-Memory` chạy ổn định trên server GPU, không lỗi import hoặc tràn RAM.

---

## 2. Paper 6 (`paper_6_qformer_mechanism`) — BLIP-2 / InstructBLIP Q-Former
- **Output**: `/root/advanced/diag_out_16/p6/EXPERIMENT_RESULTS_REPORT.md`, `paper6_metrics.tex`, `run_manifest.json`
- **Kết quả 16 mẫu (`--pgd-steps 5`)**:
  - `2x2 Causal Surgery`: $\eta_p^2(M_{\text{ViT}}) = 0.987$, $\eta_p^2(A_{\text{QF}}) = 0.000$.
  - Kết quả nhất quán với giả thuyết: nhiễu bộ nhớ ViT (`M_ViT`) chi phối gần như toàn bộ biến thiên đầu ra Q-Former so với ma trận attention (`A_QF`).

---

## 3. Paper 7 (`paper_7_qformer_phantom_slots`) — Split-Slot Hijacking & IQC Guardrail
- **Output**: `/root/advanced/diag_out_16/p7/EXPERIMENT_RESULTS_REPORT.md`, `tables/`, `summary_json/`
- **Kết quả 16 mẫu**:
  - Pipeline chạy hoàn chỉnh cả Split-Slot attack, Two-Stage ITC->ITM bypass và IQC Guardrail.
  - Trên cấu hình `tiny-offline` trọng số ngẫu nhiên, `IQC Guardrail AUROC = 0.500` (đúng kỳ vọng với trọng số chưa pretrain; khi chạy với checkpoint BLIP-2/InstructBLIP thật sẽ đo được độ phân tách thực tế).

---

## 4. Paper 8 (`paper_8_token_pruning_mechanism`) — Dynamic Visual Token Pruning
- **Output**: `/root/advanced/diag_out_16/p8/tables/*.csv`
- **Kết quả 16 mẫu (Clean vs. Adversarial GT-Token Eviction %)**:

| Model | Method | Clean GT Eviction (%) | Adv GT Eviction (%) |
| :--- | :--- | :---: | :---: |
| `llava_1_5_7b_hf` | `full_token` | 0.00% | 0.00% |
| `llava_1_5_7b_hf` | `fastv` | 86.77% | **100.00%** |
| `llava_1_5_7b_hf` | `visionzip` | 89.90% | **100.00%** |
| `llava_1_5_7b_hf` | `prumerge` | 86.77% | **100.00%** |
| `qwen2_vl_2b_instruct` | `fastv` | 18.75% | **37.50%** |
| `paligemma_3b_mix_224` | `fastv` | 71.77% | **100.00%** |
| `paligemma_3b_mix_224` | `visionzip` | 82.40% | **100.00%** |

- **Nhận xét**: Tấn công đẩy tỷ lệ loại bỏ token đối tượng thật (`Adv GT Eviction`) tăng rõ rệt so với ảnh sạch trên cả 3 kiến trúc (`llava`, `qwen2_vl`, `paligemma`).

---

## 5. Paper 9 (`paper_9_token_pruning_tradeoff`) — Compression–Latency–Security Trade-off
- **Output**: `/root/advanced/diag_out_16/p9/tables/pareto_tradeoff.csv`, `summary.json`, `provenance_manifest.json`
- **Kết quả 16 mẫu (`llava`, trích từ `pareto_tradeoff.csv`)**:

| Compression $R$ | Method | Kept Tokens | TTFT (ms) | GT Evict (Clean) | GT Evict (Std Adv) | GT Evict (Adaptive Adv) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `full_token` | 16.0 | 6.80 | 0.000 | 0.000 | 0.000 |
| `0.25` | `fastv` | 12.0 | 6.74 | 0.440 | 0.596 | 0.596 |
| `0.25` | `visionzip` | 11.0 | 6.95 | 0.486 | 0.742 | 0.742 |
| `0.25` | `sc_retention` | 12.0 | 6.77 | 0.440 | 0.596 | 0.596 |
| `0.50` | `fastv` | 8.0 | 6.62 | 0.642 | 0.975 | 0.975 |
| `0.50` | `visionzip` | 7.0 | 6.76 | 0.673 | 0.975 | 0.988 |
| `0.50` | `sc_retention` | 8.0 | 7.20 | 0.642 | 0.975 | 0.975 |
| `0.75` | `fastv` | 4.0 | 6.65 | 0.781 | 1.000 | 1.000 |
| `0.75` | `visionzip` | 3.0 | 6.78 | 0.885 | 1.000 | 1.000 |

---

## 6. Kết luận
- Toàn bộ **Paper 4 – Paper 9** đều chạy mượt mà trên server GPU RTX 4090 ở quy mô 16 mẫu, không gặp lỗi tràn RAM/VRAM hay lỗi phụ thuộc.
- Để chạy thực nghiệm chính thức cho bài báo, chỉ cần tắt `--tiny-offline` và tăng `--cohort-size` / `--num-samples` (ví dụ `100–500` mẫu trên COCO val2017).
