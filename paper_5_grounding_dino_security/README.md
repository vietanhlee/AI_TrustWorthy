# Paper 5: Cross-Modal Contamination & Open-Vocabulary Phantom Flooding in Grounding DINO (+ OWLv2, YOLO-World, RT-DETR)

Thư mục nghiên cứu độc lập 100% (*self-contained*), xây dựng theo chuẩn **Zero-Hardcode + Strict Data Provenance** và bộ kiểm định thống kê 12 mô-đun Q1.

## 1. Trọng Tâm Khoa Học
- **Open-Vocabulary Negative-Prompt Phantom Flooding (RQ1)**: Đánh giá đa chế độ prompt (`positive_only`, `pure_negative`, `mixed_pos_neg`, `prompt_length_L`, `unseen_negative`) dưới 10+ họ tấn công (`LGS-Fab`, `DTCA-Fab`, `VT-Contam`, `SemPreserve-LGS`, `TOG`, `DAG`, `Daedalus`, `Objective-Matched BCE`, `Adaptive RTC-DC`).
- **Phẫu thuật nhân quả 3 chiều $2\times 2\times 2$ (RQ2)**: Cô lập hoàn toàn 3 kênh tại ranh giới Feature Enhancer $\to$ Decoder của Grounding DINO: **Visual Memory ($M_V$)**, **Visual-to-Text Contaminated Memory ($M_T$)** *(nhánh `'010'` chứng minh ảnh nhiễu làm ô nhiễm biểu diễn text dù prompt sạch 100%)*, và **Language-Guided Query Selection ($Q$)**, kiểm định bằng **3-Way RM-ANOVA** và đối chứng với **OWLv2** (không có bi-directional enhancer).
- **So sánh đa paradigm & tác động cyber-physical (RQ3)**: Grounding DINO-T/B vs. OWLv2 vs. YOLO-World (`+NMS` vs. `NMS-free`) vs. RT-DETR (Closed-set reference) kèm *Open-Vocab Hazard Alerting* và *Clear-Corridor AEB Proxy*.
- **Phòng thủ siêu nhẹ `RTC-SSQD` & giới hạn trung thực (RQ4)**: Kết hợp *Raw-Text Consistency Gate* (đối chiếu $M_T$ với $T_{\text{raw}}$ sạch trước Feature Enhancer) và *Spatial-Semantic Query Deduplication*, đối chiếu với 8 bộ lọc hậu xử lý/tiền xử lý và `Adaptive RTC-DC`.

## 2. Khởi Chạy Nhanh
```powershell
# Chạy toàn bộ Task 0 -> Task 9 trên GPU:
.\paper_5_grounding_dino_security\run_all.ps1

# Chạy kiểm thử toàn bộ pipeline offline nhanh bằng tiny HuggingFace configs:
g:\Edge_Sec\.venv\Scripts\python.exe paper_5_grounding_dino_security\run_all_experiments.py --tiny-offline --dataset-type synthetic --cohort-size 3 --calibration-size 3 --pgd-steps 2 --seeds 42 100

# Chạy bộ kiểm thử tự động pytest:
g:\Edge_Sec\.venv\Scripts\python.exe -m pytest paper_5_grounding_dino_security\tests -v
```
