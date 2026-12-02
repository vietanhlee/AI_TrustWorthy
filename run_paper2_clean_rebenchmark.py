# -*- coding: utf-8 -*-
"""
Production Clean Re-Benchmark Orchestrator for Paper 2 (v3.0 — Paper 1 Template Standard)
=========================================================================================
Script điều phối chạy lại toàn bộ 10 Task của Paper 2 từ thư mục gốc workspace:
  - Task 0: Pre-generate Adversarial Cache (float32 Zero-Collision)
  - Task 1: Multi-Seed Benchmark & Matched-Protocol Comparison (RT-DETR vs YOLOv8 / YOLOv10)
  - Task 2: Sensitivity Sweeps (Budget eps, Iterations T, Dose-Response K_bg)
  - Task 3: Cross-Class (5 classes), Concentric Geometry Telemetry & Downstream Proxies
  - Task 4: Defense Suite (8 Post-Proc + Pareto + 2x2 Adaptive + Input Pre-Proc)
  - Task 5: 2x2 Causal Surgery Factorial Intervention + Repeated-Measures ANOVA
  - Task 6: Edge Latency Profiler & Paired TOST Timing Invariance
  - Task 7: Scientific Vector Figures (PDF + PNG 300 DPI)
  - Task 8: Strict-Provenance Publication Tables (.tex, .csv, .md)
  - Task 9: Post-Run Pipeline (Two-Tier Stats, Report, Macros, SHA256 Manifest, Audit, PDF, Pytest)
"""

import argparse
import logging
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("MasterBenchmark")

PROJECT_ROOT = Path(__file__).resolve().parent
PAPER2_DIR = PROJECT_ROOT / "paper_2_phantom_fabrication"
OUTPUTS_DIR = PAPER2_DIR / "outputs"
FIG_DIR = PAPER2_DIR / "fig"


def check_environment() -> None:
    """Kiểm tra môi trường runtime PyTorch và GPU."""
    logger.info("=" * 80)
    logger.info(" KIỂM TRA MÔI TRƯỜNG THỰC THI (ENVIRONMENT CHECK)")
    logger.info("=" * 80)
    logger.info(f"Project Root : {PROJECT_ROOT}")
    logger.info(f"Python Exec  : {sys.executable}")
    try:
        import torch
        logger.info(f"PyTorch Ver  : {torch.__version__}")
        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
            logger.info(f"Thiết bị     : CUDA ({n_gpu} GPUs: {', '.join(gpu_names)})")
        else:
            logger.info("Thiết bị     : CPU (Không tìm thấy CUDA)")
    except ImportError:
        logger.error("Không tìm thấy PyTorch! Vui lòng cài đặt PyTorch trước khi chạy.")
        sys.exit(1)


def run_master_orchestrator(args: argparse.Namespace) -> None:
    """Chuyển tiếp thực thi tới Master Orchestrator `paper_2_phantom_fabrication/run_all_experiments.py`."""
    orchestrator_script = PAPER2_DIR / "run_all_experiments.py"
    if not orchestrator_script.exists():
        logger.error(f"Không tìm thấy master orchestrator: {orchestrator_script}")
        sys.exit(1)

    cmd = [
        sys.executable,
        str(orchestrator_script),
        "--model", str(args.model),
        "--output_dir", str(OUTPUTS_DIR),
        "--fig_dir", str(FIG_DIR),
        "--device", str(args.device),
    ]

    if args.sync_only or args.stage in ("figures", "sync"):
        cmd.append("--sync_only")
        if args.skip_paper_compile:
            cmd.append("--skip_paper_compile")
    else:
        if args.folder_image:
            cmd.extend(["--folder_image", str(args.folder_image)])
        if args.annotations:
            cmd.extend(["--annotations", str(args.annotations)])
        if args.yolo_model:
            cmd.extend(["--yolo_model", str(args.yolo_model)])
        if args.yolo_nms_free_model:
            cmd.extend(["--yolo_nms_free_model", str(args.yolo_nms_free_model)])

        if args.quick_test:
            # Dùng >= 2 seeds (42,123) để vẫn xác thực được Two-Tier Stats & paired t-test
            cmd.extend(["--num_images", "10", "--seeds", "42,123"])
        else:
            if args.num_images > 0:
                cmd.extend(["--num_images", str(args.num_images)])
            cmd.extend(["--seeds", str(args.seeds)])

        if args.tasks:
            cmd.extend(["--tasks", str(args.tasks)])
        elif args.stage == "benchmark":
            cmd.extend(["--tasks", "0,1,4,7,8,9"])
        elif args.stage == "ablations":
            cmd.extend(["--tasks", "2,3,7,8,9"])
        elif args.stage == "causal":
            cmd.extend(["--tasks", "5,7,8,9"])
        elif args.stage == "latency":
            cmd.extend(["--tasks", "6,8,9"])

        if args.batch_size > 0:
            cmd.extend(["--batch_size", str(args.batch_size)])
        if args.cache_dir:
            cmd.extend(["--cache_dir", str(args.cache_dir)])
        if args.skip_cache_gen:
            cmd.append("--skip_cache_gen")
        if args.force_recompute:
            cmd.append("--force_recompute")
        if args.random_start:
            cmd.append("--random_start")
        if args.skip_paper_compile:
            cmd.append("--skip_paper_compile")

    logger.info("Khởi chạy lệnh điều phối:")
    logger.info(" ".join(cmd))

    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(PAPER2_DIR))
    elapsed = time.time() - t0
    if res.returncode != 0:
        logger.error(f"Thực nghiệm dừng lại với mã lỗi: {res.returncode}")
        sys.exit(res.returncode)
    logger.info(f"Toàn bộ chuỗi thực nghiệm hoàn tất thành công trong {elapsed / 60.0:.2f} phút.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean Re-benchmark Orchestrator for Paper 2 (v3.0)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--folder_image", type=str, default="", help="Đường dẫn thư mục ảnh COCO (e.g. val2017)")
    parser.add_argument("--annotations", type=str, default=None, help="Đường dẫn annotations instances_val2017.json")
    parser.add_argument("--model", type=str, default="r18", help="Kiến trúc RT-DETR ('r18', 'r50', 'r101', ...)")
    parser.add_argument("--yolo_model", type=str, default="", help="Checkpoint YOLOv8 tùy chỉnh")
    parser.add_argument("--yolo_nms_free_model", type=str, default="", help="Checkpoint YOLOv10 (NMS-free CNN) tùy chọn")
    parser.add_argument("--num_images", type=int, default=300, help="Số ảnh đánh giá mỗi seed")
    parser.add_argument("--max_samples", type=int, default=None, help="Alias cho --num_images")
    parser.add_argument("--seeds", type=str, default="42,123,456", help="Danh sách seeds (mặc định 42,123,456)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị: auto, cuda, cpu")
    parser.add_argument("--batch_size", type=int, default=0, help="Batch size (0 = tự động)")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "benchmark", "ablations", "causal", "latency", "figures", "sync"], help="Giai đoạn thực thi")
    parser.add_argument("--tasks", type=str, default="", help="Danh sách task ID cụ thể (0..9)")
    parser.add_argument("--cache_dir", type=str, default="", help="Thư mục adversarial cache")
    parser.add_argument("--skip_cache_gen", action="store_true", default=False, help="On-The-Fly VRAM streaming")
    parser.add_argument("--force_recompute", action="store_true", default=False, help="Tính toán lại và ghi đè cache")
    parser.add_argument("--random_start", action="store_true", default=False, help="Bật PGD random start")
    parser.add_argument("--quick_test", action="store_true", default=False, help="Smoke test nhanh 10 ảnh x 2 seeds")
    parser.add_argument("--sync_only", action="store_true", default=False, help="Chỉ chạy hậu xử lý (Tasks 7, 8, 9)")
    parser.add_argument("--skip_paper_compile", action="store_true", default=False, help="Bỏ qua biên dịch pdflatex")
    args = parser.parse_args()

    check_environment()
    if args.max_samples is not None and args.max_samples > 0:
        args.num_images = int(args.max_samples)

    telemetry_path = OUTPUTS_DIR / "paper2_complete_telemetry.json"
    if args.sync_only or args.stage in ("figures", "sync") or (not args.folder_image and telemetry_path.exists()):
        args.sync_only = True
        run_master_orchestrator(args)
        return

    if not args.folder_image:
        for cand in (PROJECT_ROOT / "data" / "coco5k" / "val2017", PROJECT_ROOT / "coco5k" / "val2017"):
            if cand.exists():
                args.folder_image = str(cand)
                break
        if not args.folder_image:
            logger.error("Vui lòng cung cấp --folder_image (hoặc dùng --sync_only nếu đã có telemetry JSON).")
            sys.exit(1)

    run_master_orchestrator(args)
    logger.info("HOÀN TẤT TOÀN DIỆN QUY TRÌNH RE-BENCHMARK CHO PAPER 2!")


if __name__ == "__main__":
    main()
