# -*- coding: utf-8 -*-
"""
Script: kaggle_run_experiments.py
Mục đích: Chạy toàn bộ chuỗi thực nghiệm Paper 1 trên môi trường GPU (Kaggle T4 x 2, P100 hoặc Google Colab).
Tự động kích hoạt CUDA, gọi Master Orchestrator (run_all_experiments.py),
và tự động nén thư mục outputs thành `paper1_experiment_results.zip` để người dùng tải về chỉ với 1 click.
"""

import argparse
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Thêm thư mục gốc vào PYTHONPATH
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import torch
from paper_1_aqsm_mechanism.experiments.config import (
    COHORT_SIZE,
    DEFAULT_MULTI_SEEDS,
    DISJOINT_CAL_SIZE,
    get_img_size,
    get_model_tag,
)


def _ensure_pycocotools_available() -> None:
    """Kiểm tra pycocotools để đối chiếu COCOeval chính thức; thử cài tự động trên môi trường Kaggle/Colab nếu thiếu."""
    try:
        import pycocotools  # noqa: F401
        return
    except ImportError:
        print(">>> [Môi trường] Chưa thấy `pycocotools`; đang thử cài đặt tự động để bật đối chiếu COCOeval chính thức...")
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "pycocotools"],
                check=False,
                timeout=120,
            )
        except Exception as exc:
            print(f">>> [Ghi chú] Không thể cài tự động pycocotools ({exc}); pipeline vẫn chạy bình thường với bộ chấm nội bộ.")


def main():
    default_seeds_str = ",".join(map(str, DEFAULT_MULTI_SEEDS))
    parser = argparse.ArgumentParser(description="Kaggle/Colab GPU Master Experiment Runner")
    parser.add_argument("--folder_image", type=str, default=None, help="Đường dẫn thư mục ảnh COCO val2017")
    parser.add_argument("--annotations", type=str, default=None, help="Đường dẫn file instances_val2017.json")
    parser.add_argument("--output_dir", type=str, default=None, help="Tuỳ chọn: thư mục lưu outputs riêng (mặc định paper_1_aqsm_mechanism/outputs)")
    parser.add_argument("--fig_dir", type=str, default=None, help="Tuỳ chọn: thư mục lưu figures riêng (mặc định paper_1_aqsm_mechanism/fig)")
    parser.add_argument("--cache_dir", type=str, default=None, help="Tuỳ chọn: thư mục cache đối kháng riêng")
    parser.add_argument("--model", type=str, default="r18", help="Kiến trúc hoặc checkpoint RT-DETR ('r18', 'r50', 'PekingU/rtdetr_r18vd', 'PekingU/rtdetr_r50vd')")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size tối ưu cho GPU (mặc định 16)")
    parser.add_argument("--max_samples", type=int, default=COHORT_SIZE, help=f"Số lượng ảnh thực nghiệm chuẩn đồng nhất (mặc định {COHORT_SIZE} ảnh)")
    parser.add_argument("--num_images", type=int, default=None, help="Alias tương đương --max_samples")
    parser.add_argument("--n_cal_disjoint", type=int, default=DISJOINT_CAL_SIZE, help=f"Số ảnh sạch hiệu chuẩn không giao từ val2017 cho Task 8 (mặc định {DISJOINT_CAL_SIZE})")
    parser.add_argument("--sweep_epsilons", type=str, default="0.5,1,2,4,8,16", help="Chuỗi epsilon /255 cho Task 5 (mặc định '0.5,1,2,4,8,16')")
    parser.add_argument("--sweep_max_samples", type=int, default=500, help="Số ảnh cho Task 5 Multi-Family Sweep (mặc định 500; <=0 để dùng bằng --max_samples)")
    parser.add_argument("--sweep_pgd_steps", type=int, default=20, help="Số bước lặp PGD cho Task 5 Multi-Family Sweep (mặc định 20)")
    parser.add_argument("--core_attacks_only", action="store_true", default=False, help="Chỉ chạy 3 tấn công gốc trong Task 5 thay vì đủ 8 họ + nhiễu Gauss")
    parser.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,8,10,11,7,9", help="Danh sách tasks cần chạy (mặc định gồm đầy đủ Task 0..11)")
    parser.add_argument("--skip_cache_gen", action="store_true", default=False, help="Bỏ qua Task 0 nếu cache đã có hoặc muốn chạy On-The-Fly")
    parser.add_argument("--force_recompute", action="store_true", default=False, help="Bắt buộc sinh lại cache từ đầu kể cả khi đã có")
    parser.add_argument("--include_sweep", action="store_true", default=False, help="Tiền sinh kèm cache eps 1,2,4,8 ra đĩa (mặc định False để Task 5 chạy streaming trên VRAM)")
    parser.add_argument("--run_sqa_ablation", action="store_true", default=True, help="Chạy Live GPU Forward Pass cho SQA và controls trong Task 8 (bật mặc định)")
    parser.add_argument("--skip_sqa_ablation", action="store_true", default=False, help="Tắt chạy Live SQA trong Task 8 nếu muốn rút ngắn thời gian")
    parser.add_argument("--run_multiseed", action="store_true", default=False, help="Bật Task 10 chạy thực nghiệm AQSM đa seed khi truyền tập --tasks tùy chỉnh")
    parser.add_argument("--seeds", type=str, default=default_seeds_str, help=f"Danh sách random seeds cho Task 4 & Task 10 (mặc định: {default_seeds_str})")
    parser.add_argument("--pgd_steps", type=int, default=15, help="Số bước lặp PGD sinh mẫu đối kháng (cố định mặc định 15)")
    parser.add_argument("--pgd_restarts", type=int, default=1, help="Số lần restart PGD mỗi ảnh (mặc định: 1)")
    parser.add_argument("--sampling_mode", type=str, default="sequential", choices=["sequential", "random"], help="Chiến lược chọn mẫu COCO ('sequential' hoặc 'random')")
    parser.add_argument("--dataset_seed", type=int, default=42, help="Seed chọn mẫu khi --sampling_mode random (mặc định 42)")
    parser.add_argument("--legacy_low_eps_steps", action="store_true", default=False, help="Giữ cắt bước <=10 cho eps<16 nếu cần tái lập cũ")
    parser.add_argument("--run_mem_penalty_sweep", action="store_true", default=True, help="Quét phạt memory lambda_mem in {5,20,50} trong Task 11 (bật mặc định)")
    parser.add_argument("--skip_mem_penalty_sweep", action="store_true", default=False, help="Tắt quét lambda_mem trong Task 11")
    parser.add_argument("--run_pgd_convergence", action="store_true", default=True, help="Chạy kiểm định hội tụ PGD T in {15,30,50} và restarts in {1,3} (bật mặc định)")
    parser.add_argument("--skip_pgd_convergence", action="store_true", default=False, help="Tắt kiểm định hội tụ PGD trong Task 11")
    parser.add_argument("--quick_mode", action="store_true", default=False, help="Chế độ nhanh: chỉ chạy 3 họ tấn công gốc ở Task 5 và bỏ qua sweep phụ ở Task 11")
    parser.add_argument("--convergence_samples", type=int, default=60, help="Số ảnh con kiểm định hội tụ PGD (mặc định: 60)")
    parser.add_argument("--skip_stats_audit", action="store_true", default=False, help="Bỏ qua hậu kiểm thống kê phi tham số")
    parser.add_argument("--latency_images", type=int, default=50, help="Số ảnh COCO đa dạng dùng cho profiling xen kẽ ở Task 6 (mặc định 50)")
    parser.add_argument("--cnn_baseline", type=str, default="retinanet", choices=["none", "retinanet", "fasterrcnn"], help="Detector CNN+NMS đối chứng ở Task 6 (mặc định retinanet)")
    parser.add_argument("--n_boot", type=int, default=1000, help="Số lần bootstrap CI đồng nhất trên pooled mAP (mặc định 1000)")
    parser.add_argument("--cross_models", type=str, default=None, help="Tuỳ chọn: danh sách model cho run_multimodel_benchmark.py (vd: 'r18,r50,rtdetrv2_r18,dfine_s,deim_s,deformable_detr_twostage,detr_r50,retinanet')")
    parser.add_argument("--cross_batch_size", type=int, default=None, help="Tuỳ chọn: batch size riêng cho Cross-Architecture Benchmark (tránh OOM khi r18 chạy batch lớn)")
    args = parser.parse_args()

    if args.num_images is not None:
        args.max_samples = args.num_images
    if args.skip_sqa_ablation:
        args.run_sqa_ablation = False
    if args.skip_mem_penalty_sweep or args.quick_mode:
        args.run_mem_penalty_sweep = False
    if args.skip_pgd_convergence or args.quick_mode:
        args.run_pgd_convergence = False
    if args.quick_mode:
        args.core_attacks_only = True

    _ensure_pycocotools_available()

    print("================================================================================")
    print(" [KAGGLE/COLAB GPU RUNNER] KHỞI CHẠY MASTER ORCHESTRATOR TRÊN GPU")
    print("================================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> Thiết bị phát hiện: {device.upper()}")
    if device == "cuda":
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f">>> GPU Hardware: {gpu_count}x {gpu_name} ({vram_gb:.2f} GB VRAM)")
        print(">>> Tốc độ dự kiến: Tăng tốc ~15x so với CPU!")
    else:
        print(">>> [CẢNH BÁO] Không tìm thấy GPU, đang chạy trên CPU.")

    # Kiểm tra dung lượng ổ đĩa đích (ưu tiên thư mục cache_dir nếu được chỉ định, vd: /dev/shm RAM-disk)
    disk_target = Path(args.cache_dir).resolve() if args.cache_dir else Path(".").resolve()
    disk_target.mkdir(parents=True, exist_ok=True)
    disk_stat = shutil.disk_usage(str(disk_target))
    free_gb = disk_stat.free / (1024 ** 3)
    total_gb = disk_stat.total / (1024 ** 3)
    print(f">>> Dung lượng đĩa khả dụng tại [{disk_target}]: {free_gb:.2f} GB / {total_gb:.2f} GB")

    if args.skip_cache_gen:
        print(">>> Cờ --skip_cache_gen ĐƯỢC BẬT: Bỏ qua Task 0 (tiền sinh cache đối kháng ra đĩa).")
        print(">>> KÍCH HOẠT CHẾ ĐỘ ON-THE-FLY VRAM STREAMING (0 GB đĩa, giải phóng VRAM theo từng batch)!")
        effective_max_samples = args.max_samples
    else:
        eff_img = int(get_img_size())
        bytes_per_sample = 3 * eff_img * eff_img * 2  # IEEE 754 float16 delta per image (50% disk footprint)
        num_attacks = 3  # aqsm, vanishing, taskpgd
        actual_dir_count = 5000
        if args.folder_image and Path(args.folder_image).is_dir():
            valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
            found_cnt = len([p for p in Path(args.folder_image).iterdir() if p.suffix.lower() in valid_exts])
            if found_cnt > 0:
                actual_dir_count = found_cnt
        est_samples = args.max_samples if (args.max_samples is not None and args.max_samples > 0) else actual_dir_count
        needed_disk_gb = (est_samples * bytes_per_sample * num_attacks) / (1024 ** 3)

        # Để an toàn, chỉ dùng tối đa 80% đĩa trống hiện có (dành 20% cho outputs, zip và OS)
        safe_disk_capacity_gb = free_gb * 0.80
        if needed_disk_gb > safe_disk_capacity_gb:
            effective_max_samples = args.max_samples
            args.skip_cache_gen = True
            print("=" * 80)
            print(f"⚠️  [BẢO VỆ DUNG LƯỢNG Ổ CỨNG & GIỮ NGUYÊN CỠ MẪU N={effective_max_samples}]")
            print(f" Tiền sinh cache đĩa cho {args.max_samples} ảnh cần {needed_disk_gb:.2f} GB cho {num_attacks} attacks,")
            print(f" vượt ngưỡng an toàn của ổ cứng khả dụng hiện tại ({free_gb:.2f} GB trống).")
            print(f" --> GIỮ NGUYÊN 100% cỡ mẫu max_samples = {effective_max_samples} ảnh (không cắt giảm số ảnh!)")
            print(" --> Tự động chuyển sang ON-THE-FLY VRAM STREAMING (0 GB đĩa) để tránh lỗi đầy ổ cứng [Errno 28].")
            print("=" * 80)
        else:
            effective_max_samples = args.max_samples

    print(f">>> Cấu hình Max Samples thực thi: {effective_max_samples} ảnh")
    print(f">>> Mô hình chỉ định            : {args.model}")

    paper_dir = WORKSPACE_DIR / "paper_1_aqsm_mechanism"
    model_tag = get_model_tag(args.model)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (paper_dir / "outputs")
    fig_dir = Path(args.fig_dir).resolve() if args.fig_dir else (paper_dir / "fig")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Chuẩn bị lệnh gọi run_all_experiments.py
    cmd = [
        sys.executable,
        str(paper_dir / "run_all_experiments.py"),
        "--device", device,
        "--batch_size", str(args.batch_size),
        "--output_dir", str(output_dir),
        "--fig_dir", str(fig_dir),
        "--model", str(args.model),
        "--n_cal_disjoint", str(args.n_cal_disjoint),
        "--sweep_epsilons", str(args.sweep_epsilons),
        "--sweep_pgd_steps", str(args.sweep_pgd_steps),
    ]
    if args.sweep_max_samples is not None and int(args.sweep_max_samples) > 0:
        cmd.extend(["--sweep_max_samples", str(args.sweep_max_samples)])
    if args.cache_dir:
        cmd.extend(["--cache_dir", str(Path(args.cache_dir).resolve())])
    if args.core_attacks_only:
        cmd.append("--core_attacks_only")

    if effective_max_samples is not None:
        cmd.extend(["--max_samples", str(effective_max_samples)])
    if args.folder_image:
        cmd.extend(["--folder_image", str(args.folder_image)])
    if args.annotations:
        cmd.extend(["--annotations", str(args.annotations)])
    if args.tasks:
        cmd.extend(["--tasks", str(args.tasks)])
    if args.skip_cache_gen:
        cmd.append("--skip_cache_gen")
    if args.force_recompute:
        cmd.append("--force_recompute")
    if args.include_sweep:
        cmd.append("--include_sweep")
    if args.run_sqa_ablation:
        cmd.append("--run_sqa_ablation")
    if args.run_multiseed:
        cmd.append("--run_multiseed")
    if args.seeds:
        cmd.extend(["--seeds", str(args.seeds)])
    if args.pgd_steps is not None:
        cmd.extend(["--pgd_steps", str(args.pgd_steps)])
    cmd.extend(["--pgd_restarts", str(args.pgd_restarts)])
    cmd.extend(["--sampling_mode", str(args.sampling_mode)])
    cmd.extend(["--dataset_seed", str(args.dataset_seed)])
    if args.legacy_low_eps_steps:
        cmd.append("--legacy_low_eps_steps")
    if args.run_mem_penalty_sweep:
        cmd.append("--run_mem_penalty_sweep")
    if args.run_pgd_convergence:
        cmd.append("--run_pgd_convergence")
        cmd.extend(["--convergence_samples", str(args.convergence_samples)])
    if args.skip_stats_audit:
        cmd.append("--skip_stats_audit")
    cmd.extend(["--latency_images", str(args.latency_images)])
    cmd.extend(["--cnn_baseline", str(args.cnn_baseline)])
    cmd.extend(["--n_boot", str(args.n_boot)])

    start_time = time.time()
    print(f"\n>>> Đang thực thi lệnh: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(WORKSPACE_DIR))

    if result.returncode != 0:
        print(f"\n[LỖI] Thực nghiệm thất bại với mã thoát: {result.returncode}")
        sys.exit(result.returncode)

    if args.cross_models:
        cross_bs = int(args.cross_batch_size) if args.cross_batch_size is not None else min(int(args.batch_size), 16)
        mm_cmd = [
            sys.executable,
            str(paper_dir / "tools" / "run_multimodel_benchmark.py"),
            "--models", str(args.cross_models),
            "--max_samples", str(effective_max_samples if effective_max_samples is not None else 1000),
            "--batch_size", str(cross_bs),
            "--device", device,
            "--output_dir", str(output_dir),
            "--pgd_steps", str(args.pgd_steps),
            "--pgd_restarts", str(args.pgd_restarts),
            "--sampling_mode", str(args.sampling_mode),
            "--dataset_seed", str(args.dataset_seed),
            "--n_boot", str(args.n_boot),
        ]
        if args.cache_dir:
            mm_cmd.extend(["--cache_dir", str(Path(args.cache_dir).resolve())])
        if args.folder_image:
            mm_cmd.extend(["--folder_image", str(args.folder_image)])
        if args.annotations:
            mm_cmd.extend(["--annotations", str(args.annotations)])
        print(f"\n>>> Đang chạy Cross-Architecture Benchmark: {' '.join(mm_cmd)}\n")
        mm_res = subprocess.run(mm_cmd, cwd=str(WORKSPACE_DIR))
        if mm_res.returncode != 0:
            print(f"\n[LỖI] Cross-Architecture Benchmark thất bại với mã thoát: {mm_res.returncode}")
            sys.exit(mm_res.returncode)

    elapsed = time.time() - start_time
    print(f"\n>>> Toàn bộ thực nghiệm hoàn thành xuất sắc trong: {elapsed:.2f}s ({elapsed/60:.2f} phút)!")

    # Đóng gói thư mục outputs và fig thành file ZIP có hậu tố model (tránh ghi đè giữa r18 và r50) + bản alias chuẩn
    tagged_zip_path = WORKSPACE_DIR / f"paper1_experiment_results_{model_tag}_n{effective_max_samples}.zip"
    zip_path = WORKSPACE_DIR / "paper1_experiment_results.zip"
    print(f"\n>>> Đang đóng gói kết quả vào file ZIP: {tagged_zip_path.name}...")
    with zipfile.ZipFile(tagged_zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zipf:
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                file_full = Path(root) / file
                arcname = Path("outputs") / file_full.relative_to(output_dir)
                zipf.write(file_full, arcname)
        for root, dirs, files in os.walk(fig_dir):
            for file in files:
                file_full = Path(root) / file
                arcname = Path("fig") / file_full.relative_to(fig_dir)
                zipf.write(file_full, arcname)
    try:
        shutil.copyfile(tagged_zip_path, zip_path)
    except Exception:
        pass

    print(f">>> [HOÀN TẤT] File kết quả theo model: {tagged_zip_path.resolve()} ({tagged_zip_path.stat().st_size / 1e6:.1f} MB)")
    print(f">>> [ALIAS]    File kết quả mặc định  : {zip_path.resolve()}")
    print(">>> Bạn có thể tải file ZIP trên về máy và giải nén vào thư mục dự án.")


if __name__ == "__main__":
    main()
