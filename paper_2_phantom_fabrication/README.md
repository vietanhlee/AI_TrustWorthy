# Paper 2: Adversarial Object Fabrication in Real-Time Detection Transformers (RT-DETR)

> **Kiến trúc kỹ thuật**: Đồng bộ 100% theo chuẩn Production & Strict Data Provenance của Paper 1 (`paper_1_aqsm_mechanism`)  
> **Nguyên tắc liêm chính khoa học**: 100% đo đạc thực nghiệm thật, thống kê phi tham số 2 tầng (Two-Tier Statistics), khóa SHA256 cho toàn bộ dữ liệu và **tuyệt đối ZERO hardcode / fallback số tĩnh**.

---

## 1. Cấu trúc Thư mục (Architecture Overview)

```text
paper_2_phantom_fabrication/
├── README.md                              # Tài liệu kiến trúc, ánh xạ bảng/hình và hướng dẫn chạy
├── main_phantom.tex / .pdf                # Bản thảo LaTeX và PDF biên dịch chuẩn tạp chí
├── run_all_experiments.py                 # Master Orchestrator điều phối 10 Task cô lập tiến trình
├── kaggle_run_experiments.py              # Kaggle GPU Runner (Disk Guard + On-The-Fly VRAM + Tagged ZIP)
├── run_all.sh / run_all.ps1               # Wrapper CLI đa nền tảng (Linux / Kaggle / Windows PowerShell)
│
├── core/                                  # Hạ tầng lõi (Geometry, Cache, Causal Surgery, COCO GT)
│   ├── adv_cache.py                       # Zero-Collision float32 memmap cache (gắn model_tag, k_fake, pgd_seed)
│   ├── causal_surgery.py                  # Can thiệp nhân quả 2x2 (Encoder Memory vs Query Selection)
│   ├── coco_gt.py                         # Streaming DataLoader & đánh giá COCO/VOC mAP
│   ├── geometry_telemetry.py              # Đo hình học hộp ma đồng tâm (Center dist, IoU, IoMin, S3/S4/S5 -> Decoder Area)
│   ├── hardware.py                        # Tự động nhận diện GPU/CPU và đo độ trễ phần cứng
│   ├── matcher.py                         # Khớp hộp GT và định nghĩa Phantom nghiêm ngặt (IoU < 0.30)
│   └── mechanism_instrumentation.py       # Trích xuất encoder memory & top-k query slots trên RT-DETR
│
├── attacks/                               # Động cơ tấn công đối kháng
│   ├── phantom_attacks.py                 # EQF, DQF, EQF_Preserve, RAB_EQF, Untargeted_PGD, DC_EQF, DC_DQF (+ random_start, restarts)
│   └── yolo_attacks.py                    # Matched-Protocol YOLOv8 (Localized & Dispersed TOG) + YOLOv10 (NMS-free CNN)
│
├── defenses/                              # Phòng thủ hậu xử lý & tiền xử lý (Fair Unified Decoding)
│   ├── sqd_filter.py                      # Spatial Query Dispersion (SQD-Filter) tách biệt khỏi bước decode
│   └── baseline_defenses.py               # 8 bộ lọc hậu xử lý + Isolated Filter Latency Profiler + Pareto Frontier Sweep + 4 Input Pre-Proc
│
├── downstream/                            # Proxy phân tích tác động Cyber-Physical
│   ├── bytetrack_sim.py                   # Ma trận chi phí Hungarian (Kalman Tracks vs Detections) & Phantom Hijack Rate
│   └── aeb_simulation.py                  # AEB Pinhole Projection (tách bạch All-Box vs Phantom-Only vs Clear-Corridor)
│
├── experiments/
│   ├── config.py                          # Single Source of Truth (Multi-Model R18/R50/R101/v2, Dynamic Getters)
│   ├── streaming_evaluator.py             # Đánh giá streaming 0-OOM tích hợp geometry telemetry & matched YOLO
│   ├── stage1_benchmark.py                # Động cơ Task 1 (Multi-Seed + Matched-Protocol + Two-Tier Stats)
│   ├── engines/                           # Động cơ từng stage: cache, ablation, downstream, defense, figures, post_run
│   └── tasks/                             # 10 CLI Tasks độc lập (task0 .. task9) + shims tương thích ngược
│
├── tools/                                 # Bộ công cụ kiểm toán nguồn gốc & đa mô hình chuẩn Paper 1
│   ├── compute_nonparametric_statistics.py # Thống kê 2 tầng (Wilcoxon, r_rb, Bootstrap 95% CI, Holm, ICC, RM-ANOVA, TOST)
│   ├── generate_publication_tables.py     # Sinh bảng LaTeX/CSV/MD (Strict Provenance — Zero Hardcode)
│   ├── generate_data_provenance_manifest.py # Khóa toàn bộ artifact JSON/CSV/Table/PDF bằng SHA256
│   ├── audit_data_provenance.py           # Kiểm toán SHA256 + đối chiếu động Telemetry <-> main_phantom.tex
│   └── run_multimodel_benchmark.py        # Trình chạy đa kiến trúc 1 lệnh (--models r18,r50)
│
├── utils/                                 # Tiện ích chuẩn hóa: cli.py, device.py, io_helpers.py (allow_nan=False), stats.py
├── tests/                                 # Bộ kiểm thử đơn vị, AST/import audit & anti-hardcode tests
└── outputs/                               # Đầu ra chuẩn kiểm toán Paper 1
    ├── summary_json/                      # JSON tổng hợp từng bảng (table1..table6, nonparametric_statistics)
    ├── raw_csv/                           # Dữ liệu thô theo từng ảnh (phục vụ kiểm toán thống kê)
    ├── tables/                            # Bảng xuất bản tự sinh (.tex, .csv, all_tables.tex, all_tables.md)
    ├── audit_streams/                     # Nhật ký kiểm toán JSONL theo từng ảnh
    ├── data_provenance_manifest.json      # Chữ ký SHA256 của mọi artifact
    ├── cohort_image_ids.json              # Khóa danh sách COCO image_ids + SHA256
    └── final_experiment_manifest.json     # Siêu dữ liệu tái lập hoàn chỉnh (Git, PyTorch, CLI, Hardware)
```

---

## 2. Chu trình Thực nghiệm 10 Tasks & Ánh xạ Nguồn gốc (Provenance Map)

| Task | Tên Nhiệm vụ | Bảng / Hình liên kết | JSON Tổng hợp (`outputs/summary_json/`) | Dữ liệu thô (`outputs/raw_csv/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Task 0** | Pre-generate Adversarial Cache (`float32`, Zero-Collision) | Cache cho Tasks 1–4 | — | `cache/adv_cache_640/*.npy` |
| **Task 1** | Multi-Seed Benchmark & Matched-Protocol Comparison | **Table 1**, **Fig 1** | `table1_multiseed_benchmark.json` | `stage1_multiseed_per_image.csv` |
| **Task 2** | Sensitivity Sweeps ($\epsilon$, $T$, Dose-Response $K_{\text{bg}}$) | **Table 2** | `table2_sensitivity_sweeps.json` | `stage2_sensitivity_per_image.csv` |
| **Task 3** | Cross-Class (5 classes), Concentric Geometry & Downstream | **Table 3**, **Fig 2, 3** | `table3_downstream_impact.json` | `stage3_downstream_per_image.csv` |
| **Task 4** | 8 Post-Proc Defenses, Pareto Sweeps, 2×2 Adaptive & Pre-Proc | **Table 4**, **Fig 4, 5** | `table4_defense_evaluation.json` | `stage4_defense_evaluation.csv` |
| **Task 5** | 2×2 Causal Surgery (Memory vs Query + RM-ANOVA) | **Table 5**, **Fig 6** | `table5_causal_surgery.json` | `causal_surgery_per_image.csv` |
| **Task 6** | Edge Latency Profiler & Paired TOST Invariance | **Table 6** | `table6_latency_profile.json` | `latency_profiler_raw.csv` |
| **Task 7** | Generate Scientific Vector Figures | **Figures 1–6** | Đọc động từ Telemetry | `fig/fig*.pdf`, `fig/fig*.png` |
| **Task 8** | Generate Publication Tables (Zero Hardcode) | **Tables 1–6** | Đọc từ `summary_json/` | `outputs/tables/all_tables.{tex,md}` |
| **Task 9** | Post-Run Pipeline (Stats, Report, Manifest, Audit, PDF, Pytest) | Toàn bộ bài báo | `nonparametric_statistics_summary.json` | `data_provenance_manifest.json` |

---

## 3. Hướng dẫn Thực thi (Execution Guide)

### 3.1. Chạy toàn bộ 10 Tasks trên Kaggle GPU (Khuyến nghị — On-The-Fly Disk Guard)
```bash
python paper_2_phantom_fabrication/kaggle_run_experiments.py \
  --folder_image "/kaggle/input/datasets/huecute/coco5k/coco5k/val2017" \
  --annotations "/kaggle/input/datasets/huecute/coco5k/coco5k/annotations/instances_val2017.json" \
  --model r18 \
  --max_samples 300 \
  --seeds 42,123,456 \
  --skip_cache_gen
```

### 3.2. Chạy đa kiến trúc 1 lệnh (RT-DETR-R18 vs RT-DETR-R50)
```bash
python paper_2_phantom_fabrication/tools/run_multimodel_benchmark.py \
  --models r18,r50 \
  --folder_image "/kaggle/input/datasets/huecute/coco5k/coco5k/val2017" \
  --max_samples 300 \
  --seeds 42,123,456
```

### 3.3. Chạy trên Linux / Bash hoặc Windows PowerShell
```bash
# Linux / Kaggle / Colab
bash paper_2_phantom_fabrication/run_all.sh \
  --model r18 \
  --folder_image "/path/to/coco/val2017" \
  --max_samples 300 \
  --skip_cache_gen

# Chế độ hậu xử lý & kiểm toán tức thì từ telemetry đã có (Tasks 7, 8, 9)
bash paper_2_phantom_fabrication/run_all.sh --sync_only
```

### 3.4. Chạy Kiểm toán Nguồn gốc & Bộ Kiểm thử (Verification)
```bash
python paper_2_phantom_fabrication/tools/generate_publication_tables.py
python paper_2_phantom_fabrication/tools/generate_data_provenance_manifest.py
python paper_2_phantom_fabrication/tools/audit_data_provenance.py
pytest paper_2_phantom_fabrication/tests -v
```
