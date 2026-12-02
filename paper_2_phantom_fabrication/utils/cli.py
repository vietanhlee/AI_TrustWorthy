# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.utils.cli
Mục đích: Khởi tạo ArgumentParser chuẩn hóa cho toàn bộ các Task của Paper 2,
đồng bộ 100% về quy ước cờ dòng lệnh với Paper 1 (`--model`, `--max_samples`/`--num_images`,
`--sampling_mode`, `--dataset_seed`, `--pgd_steps`, `--pgd_restarts`, `--random_start`, ...).
"""

import argparse
from pathlib import Path
from typing import Optional

from paper_2_phantom_fabrication.experiments.config import (
    ADV_CACHE_DIR,
    COCO_ANN_FILE,
    COCO_VAL_DIR,
    COHORT_SIZE,
    DATASET_SEED,
    DEFAULT_MULTI_SEEDS,
    DEFAULT_TARGET_CLASS,
    DQF_FAKE_QUERIES,
    EQF_FAKE_QUERIES,
    MODEL_NAME,
    OUTPUTS_DIR,
    PGD_NUM_STEPS,
    PGD_RESTARTS,
    SAMPLING_MODE,
    YOLO_MATCHED_FAKE_ANCHORS,
)


def create_base_parser(
    description: str,
    task_name: Optional[str] = None,
) -> argparse.ArgumentParser:
    """
    Tạo parser chuẩn hóa chứa các tham số dòng lệnh cốt lõi của Paper 2,
    tương thích ngược hoàn toàn với các cờ cũ đồng thời đồng bộ với Paper 1.
    """
    prefix = f"[{task_name}] " if task_name else ""
    default_seeds_str = ",".join(map(str, DEFAULT_MULTI_SEEDS))
    parser = argparse.ArgumentParser(
        description=f"{prefix}{description}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 1. Tham số dữ liệu đầu vào & Mô hình
    parser.add_argument(
        "--folder_image",
        type=str,
        default=str(COCO_VAL_DIR),
        help="Đường dẫn thư mục ảnh COCO (ví dụ: val2017)",
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=str(COCO_ANN_FILE) if Path(COCO_ANN_FILE).exists() else None,
        help="Đường dẫn file instances_val2017.json (tự động dò tìm nếu None)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODEL_NAME),
        help="Kiến trúc hoặc checkpoint RT-DETR ('r18', 'r50', 'r101', 'rtdetrv2_r18', ...)",
    )
    parser.add_argument(
        "--yolo_model",
        type=str,
        default="",
        help="Checkpoint YOLOv8 (NMS-based CNN) tùy chỉnh (tự động tìm yolov8s.pt / yolov8n.pt nếu rỗng)",
    )
    parser.add_argument(
        "--yolo_nms_free_model",
        type=str,
        default="",
        help="Tùy chọn: checkpoint YOLOv10 (NMS-free CNN, vd yolov10n.pt) để cô lập NMS-free vs Transformer",
    )

    # 2. Tham số lưu trữ đầu ra
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUTS_DIR),
        help="Thư mục xuất kết quả (summary_json, raw_csv, tables, audit_streams)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=str(ADV_CACHE_DIR),
        help="Thư mục lưu trữ bộ nhớ đệm đối kháng .npz/.npy chuẩn float32",
    )

    # 3. Tham số thiết bị phần cứng & tài nguyên
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị tính toán (auto / cuda / cpu)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size suy luận (0 hoặc None = tự động tối ưu theo VRAM)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Số luồng CPU tối đa cho PyTorch",
    )

    # 4. Tham số mẫu, chiến lược lấy mẫu và hạt giống
    parser.add_argument(
        "--num_images",
        type=int,
        default=0,
        help=f"Số ảnh xử lý (0 = dùng mặc định/toàn bộ; alias --max_samples, chuẩn cohort={COHORT_SIZE})",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Alias tương đương --num_images (đồng bộ CLI với Paper 1)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=default_seeds_str,
        help="Danh sách random seeds cho đánh giá đa hạt giống (phân tách bởi dấu phẩy)",
    )
    parser.add_argument(
        "--sampling_mode",
        type=str,
        default=SAMPLING_MODE,
        choices=["sequential", "random"],
        help="Chiến lược chọn mẫu COCO ('random' theo seed hoặc 'sequential')",
    )
    parser.add_argument(
        "--dataset_seed",
        type=int,
        default=DATASET_SEED,
        help="Seed cố định khi lấy mẫu ảnh",
    )

    # 5. Tham số giao thức tấn công đối kháng
    parser.add_argument(
        "--pgd_steps",
        type=int,
        default=PGD_NUM_STEPS,
        help="Số bước lặp PGD chuẩn cho EQF/DQF/Untargeted",
    )
    parser.add_argument(
        "--pgd_restarts",
        type=int,
        default=PGD_RESTARTS,
        help="Số lần restart PGD mỗi ảnh",
    )
    parser.add_argument(
        "--random_start",
        action="store_true",
        default=False,
        help="Bật khởi tạo nhiễu ngẫu nhiên đều U(-eps, +eps) trước bước PGD đầu tiên (Algorithm 1)",
    )
    parser.add_argument(
        "--target_class",
        type=int,
        default=DEFAULT_TARGET_CLASS,
        help="Chỉ số lớp COCO mục tiêu cần chế tạo (mặc định 1 = bicycle)",
    )
    parser.add_argument(
        "--k_fake_eqf",
        type=int,
        default=EQF_FAKE_QUERIES,
        help="Số lượng background anchors mục tiêu cho EQF",
    )
    parser.add_argument(
        "--k_fake_dqf",
        type=int,
        default=DQF_FAKE_QUERIES,
        help="Số lượng inactive decoder queries mục tiêu cho DQF",
    )
    parser.add_argument(
        "--k_fake_yolo",
        type=int,
        default=YOLO_MATCHED_FAKE_ANCHORS,
        help="Số lượng background grid cells mục tiêu cho YOLO (mặc định khớp k_fake_eqf=50)",
    )

    # 6. Cờ điều khiển Cache
    parser.add_argument(
        "--skip_cache_gen",
        action="store_true",
        default=False,
        help="Bỏ qua tiền sinh cache đĩa -> Chạy On-The-Fly VRAM streaming (0 GB đĩa)",
    )
    parser.add_argument(
        "--force_recompute",
        action="store_true",
        default=False,
        help="Bắt buộc tính toán lại từ đầu và ghi đè cache hiện có",
    )

    return parser


def resolve_effective_num_images(args: argparse.Namespace, fallback: int = 0) -> int:
    """Hợp nhất giá trị từ --max_samples và --num_images (ưu tiên cờ nào khác 0/None)."""
    if getattr(args, "max_samples", None) is not None and int(args.max_samples) > 0:
        return int(args.max_samples)
    if getattr(args, "num_images", None) is not None and int(args.num_images) > 0:
        return int(args.num_images)
    return int(fallback)
