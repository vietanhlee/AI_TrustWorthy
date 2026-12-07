# Paper 4: The Softmax-Free Security Paradox & Pooling Causal Surgery (CLIP vs. SigLIP / SigLIP 2 / ALIGN / BLIP)

Thư mục nghiên cứu độc lập 100% (*self-contained*, sẵn sàng đóng gói Supplementary Code Archive), thiết kế theo chuẩn **Zero-Hardcode + Strict Data Provenance**.

## 1. Trọng Tâm Khoa Học
- **Nghịch lý Softmax-Free (RQ1)**: Phân tách nhân quả $2\times 2$ (*Training Objective $\times$ Inference Normalization*) giữa CLIP/ALIGN (Softmax InfoNCE) và SigLIP/SigLIP 2 (Pairwise Sigmoid) dưới tấn công **Multi-Concept Semantic Flooding (MCF)**.
- **Phẫu thuật nhân quả $2\times 2$ tại nút cổ chai Pooling (RQ2)**: Tách chính xác *Patch Value Memory ($V_{\text{patch}}$)* khỏi *Pooling Attention Routing ($A_{\text{pool}}$)* ở lớp cuối CLIP (`[CLS]` attention) và đầu `MAP` của SigLIP / SigLIP 2 (sai số tái tạo $< 10^{-4}$), kèm kiểm định *Cross-Objective Ranking Inversion* và hồi quy phân nhóm theo ảnh ($\Delta R^2_{\mathrm{cv}}$, VIF, GBDT).
- **So sánh đa kiến trúc & tác động hạ nguồn (RQ3)**: Ma trận chuyển giao hộp đen $M\times M$ qua 5 họ (**CLIP**, **SigLIP**, **SigLIP 2**, **ALIGN CNN**, **BLIP ITC vs. ITM Reranker**), kèm *I2T Retrieval Hubness*, *Zero-Shot Content Moderation Proxy* và *Multimodal RAG Poisoning Proxy*.
- **Phòng thủ siêu nhẹ & giới hạn trung thực (RQ4)**: Đề xuất **HHG** (*Hyperspherical Hubness & Margin-Entropy Guardrail*, hiệu chỉnh trên $N_{\text{cal}}$ độc lập) so sánh với 8 baselines dưới cả `MCF` lẫn `Adaptive-MCF`.

## 2. Khởi Chạy Nhanh
```powershell
# Chạy toàn bộ Task 0 -> Task 9 trên GPU (cấu hình tại configs/default.yaml):
.\paper_4_clip_siglip_paradox\run_all.ps1

# Chạy kiểm thử toàn bộ pipeline offline nhanh bằng tiny HuggingFace configs:
g:\Edge_Sec\.venv\Scripts\python.exe paper_4_clip_siglip_paradox\run_all_experiments.py --tiny-offline --dataset-type synthetic --cohort-size 4 --calibration-size 4 --pgd-steps 2 --seeds 42 100

# Chạy bộ kiểm thử tự động pytest:
g:\Edge_Sec\.venv\Scripts\python.exe -m pytest paper_4_clip_siglip_paradox\tests -v
```
