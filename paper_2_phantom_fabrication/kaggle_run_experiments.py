# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.kaggle_run_experiments
Mục đích: Script chuyên biệt khởi chạy toàn bộ chuỗi thực nghiệm Paper 2 (Tasks 0..9)
trên Kaggle GPU theo đúng chuẩn Paper 1:
  - Tự động dò tìm thư mục ảnh COCO val2017 trong `/kaggle/input`.
  - Disk Guard tự động: nếu ổ đĩa `/kaggle/working` trống < 15 GB -> tự bật `--skip_cache_gen`
    (On-The-Fly VRAM streaming, 0 GB đĩa).
  - Hỗ trợ đa mô hình `--model r18/r50`, `--max_samples`/`--num_images`, `--quick_mode`, `--random_start`.
  - Tự động đóng gói ZIP gắn thẻ `paper2_experiment_results_{model_tag}_n{N}.zip` + bản alias.
"""

import argparse
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    COHORT_SIZE,
    MODEL_NAME,
    get_model_tag,
    resolve_model_name,
)
from paper_2_phantom_fabrication.utils.device import detect_hardware


def discover_kaggle_coco_dir() -> Optional[Path]:
    """Tự động dò tìm đường dẫn thư mục ảnh val2017 trên Kaggle hoặc workspace."""
    candidates = [
        Path("/kaggle/input/datasets/huecute/coco5k/coco5k/val2017"),
        Path("/kaggle/input/coco-2017-dataset/coco2017/val2017"),
        Path("/kaggle/input/coco2017/val2017"),
        Path("/kaggle/input/coco-val2017/val2017"),
        Path("/kaggle/input/coco-2017/val2017"),
        Path("/kaggle/input/val2017"),
        PACKAGE_DIR / "data" / "coco5k" / "val2017",
        WORKSPACE_DIR / "coco5k" / "val2017",
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.glob("**/val2017"):
            if p.is_dir():
                return p
    return None


def zip_results(outputs_dir: Path, fig_dir: Path, zip_dest: Path) -> None:
    """Đóng gói toàn bộ outputs (summary_json, raw_csv, tables, manifest) và biểu đồ thành ZIP."""
    zip_dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as zipf:
        if outputs_dir.exists():
            for root, _, files in os.walk(outputs_dir):
                for f in files:
                    full_p = Path(root) / f
                    rel_p = full_p.relative_to(outputs_dir.parent)
                    zipf.write(full_p, arcname=str(rel_p))
        if fig_dir.exists():
            for root, _, files in os.walk(fig_dir):
                for f in files:
                    full_p = Path(root) / f
                    rel_p = full_p.relative_to(fig_dir.parent)
                    zipf.write(full_p, arcname=str(rel_p))
    print(f"\n[KAGGLE PACKAGE] Đã đóng gói thành công: {zip_dest} ({zip_dest.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kaggle GPU Runner for Paper 2 (Paper 1 Template Standard)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--folder_image", type=str, default="", help="Đường dẫn thư mục ảnh val2017 (tự tìm nếu trống)")
    parser.add_argument("--annotations", type=str, default="", help="Đường dẫn file annotations JSON (tự tìm nếu trống)")
    parser.add_argument("--model", type=str, default=str(MODEL_NAME), help="Kiến trúc RT-DETR ('r18', 'r50', ...)")
    parser.add_argument("--yolo_model", type=str, default="", help="Checkpoint YOLOv8 tùy chỉnh")
    parser.add_argument("--yolo_nms_free_model", type=str, default="", help="Checkpoint YOLOv10 (NMS-free CNN) tùy chọn")
    parser.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,7,8,9", help="Danh sách task ID thực thi")
    parser.add_argument("--num_images", type=int, default=COHORT_SIZE, help="Số ảnh đánh giá mỗi seed")
    parser.add_argument("--max_samples", type=int, default=None, help="Alias cho --num_images (chuẩn Paper 1)")
    parser.add_argument("--seeds", type=str, default="42,123,456", help="Danh sách seeds cho Task 1")
    parser.add_argument("--batch_size", type=int, default=0, help="Batch size (0 = auto)")
    parser.add_argument("--quick_mode", action="store_true", default=False, help="Smoke test nhanh N=10 ảnh, 2 seeds")
    parser.add_argument("--random_start", action="store_true", default=False, help="Bật PGD random start")
    parser.add_argument("--skip_cache_gen", action="store_true", default=False, help="Bỏ qua sinh cache đĩa -> On-The-Fly VRAM")
    parser.add_argument("--force_recompute", action="store_true", default=False, help="Bắt buộc tính toán lại từ đầu")
    args = parser.parse_args()

    img_folder = Path(args.folder_image) if args.folder_image else discover_kaggle_coco_dir()
    if img_folder is None or not img_folder.exists():
        print("[LỖI] Không tìm thấy thư mục ảnh COCO val2017!")
        print("Vui lòng truyền --folder_image /kaggle/input/.../val2017")
        sys.exit(1)

    resolved_model = resolve_model_name(args.model)
    m_tag = get_model_tag(resolved_model)
    eff_n = 10 if args.quick_mode else (int(args.max_samples) if args.max_samples else int(args.num_images))

    working_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else PACKAGE_DIR
    outputs_dir = working_dir / f"outputs_{m_tag}"
    fig_dir = working_dir / f"fig_{m_tag}"
    cache_dir = working_dir / "cache" / "adv_cache_640"

    # Kaggle Disk Guard (chuẩn Paper 1)
    free_gb = shutil.disk_usage(working_dir).free / (1024 ** 3)
    skip_cache = args.skip_cache_gen
    if free_gb < 15.0 and not skip_cache:
        print(f"[KAGGLE DISK GUARD] Ổ đĩa trống ({free_gb:.2f} GB < 15 GB) -> Tự bật --skip_cache_gen (On-The-Fly VRAM).")
        skip_cache = True

    hw_info = detect_hardware("auto")
    print("=" * 80)
    print(" KHỞI ĐỘNG KAGGLE EXPERIMENTS RUNNER - PAPER 2 (v3.0)")
    print(f" Kiến trúc        : {resolved_model} ({m_tag})")
    print(f" Thư mục ảnh      : {img_folder} | N={eff_n} | Seeds={args.seeds}")
    print(f" Thiết bị         : {hw_info['primary_device']} ({hw_info.get('num_gpus', 0)} GPUs)")
    print(f" Dung lượng đĩa   : {free_gb:.2f} GB | On-The-Fly Cache Bypass: {skip_cache}")
    print(f" Thư mục đầu ra   : {outputs_dir}")
    print("=" * 80)

    cmd = [
        sys.executable,
        str(PACKAGE_DIR / "run_all_experiments.py"),
        "--model", resolved_model,
        "--folder_image", str(img_folder),
        "--tasks", str(args.tasks),
        "--num_images", str(eff_n),
        "--seeds", str(args.seeds),
        "--batch_size", str(args.batch_size),
        "--cache_dir", str(cache_dir),
        "--output_dir", str(outputs_dir),
        "--fig_dir", str(fig_dir),
        "--skip_paper_compile",
    ]
    if args.annotations:
        cmd.extend(["--annotations", str(Path(args.annotations).resolve())])
    if args.yolo_model:
        cmd.extend(["--yolo_model", str(args.yolo_model)])
    if args.yolo_nms_free_model:
        cmd.extend(["--yolo_nms_free_model", str(args.yolo_nms_free_model)])
    if args.quick_mode:
        cmd.append("--quick_mode")
    if args.random_start:
        cmd.append("--random_start")
    if skip_cache:
        cmd.append("--skip_cache_gen")
    if args.force_recompute:
        cmd.append("--force_recompute")

    ret = subprocess.call(cmd, cwd=str(PACKAGE_DIR))
    if ret == 0:
        tagged_zip = working_dir / f"paper2_experiment_results_{m_tag}_n{eff_n}.zip"
        alias_zip = working_dir / "paper2_experiment_results.zip"
        zip_results(outputs_dir, fig_dir, tagged_zip)
        shutil.copy2(tagged_zip, alias_zip)
        print(f"[KAGGLE ALIAS] Đã sao chép bản alias: {alias_zip}")
    else:
        print(f"\n[LỖI] Chuỗi thực nghiệm kết thúc với mã lỗi: {ret}")
    sys.exit(ret)


if __name__ == "__main__":
    main()
