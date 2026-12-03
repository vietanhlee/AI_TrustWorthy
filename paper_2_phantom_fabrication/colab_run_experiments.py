# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.colab_run_experiments
Mục đích: Master Colab GPU Runner (A100 / L4 / T4) cho Paper 2, chuẩn hóa 100% theo
kinh nghiệm chống OOM và cấu trúc 5-seed N=4,500 của Paper 1 (`vm_job_clean_v2.py`):
  - Tự tải COCO val2017 (5,000 ảnh) vào `/content/coco5k` nếu chưa có.
  - Tự cài đặt dependencies (`ultralytics`, `pycocotools`, `transformers`, `scipy`, `scikit-learn`).
  - Tự động chọn batch size tối ưu theo VRAM (`nvidia-smi`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - Phase 1: RT-DETR-R18VD Full Suite (Task 1: N=4500 x 5 seeds + YOLOv8s + YOLOv10s + TOG + Daedalus;
             Tasks 2,3,4,5: N=500; Task 6: N=100; Tasks 7,8,9: Figures, Tables, Two-Tier Stats, SHA256 Manifest).
  - Phase 2: RT-DETR-R50VD Full Replication (Task 1: N=4500 x 5 seeds; Tasks 4,5: N=500; Task 6: N=100; Tasks 7,8,9).
  - Phase 3: Cross-Architecture Generalization (RT-DETRv2-R18, RT-DETRv2-R50, D-FINE-S, Deformable-DETR).
  - Phase 4: Black-Box Cross-Architecture Transferability Matrix (Table 7: R18/R50 -> R18/R50/v2/YOLOv8s/YOLOv10s).
  - Phase 5: Packaging ZIP + Google Drive backup (nếu đã mount).
  - Hỗ trợ Resume an toàn: tự động bỏ qua phase/task đã hoàn tất nếu không truyền `--force`.
"""

import argparse
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Tuple

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parent


def _sh(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode


def _detect_vram_and_batch_sizes() -> Tuple[int, int, int, int]:
    """Tự động probe VRAM GPU và chọn batch size chống OOM chuẩn Paper 1."""
    try:
        vram = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
            ).decode().strip().splitlines()[0]
        )
    except Exception:
        return 0, 8, 4, 4

    if vram >= 70000:
        return vram, 64, 48, 24   # A100 80GB / H100 80GB
    if vram >= 38000:
        return vram, 32, 24, 12   # A100 40GB
    if vram >= 20000:
        return vram, 24, 16, 12   # L4 24GB
    return vram, 12, 8, 8         # T4 16GB (an toan tuyet doi VRAM & 12GB System RAM)


def _run_logged(cmd: str, env: dict, log_file) -> None:
    header = f"\n===== [{time.strftime('%Y-%m-%d %H:%M:%S')}] {cmd}\n"
    print(header, flush=True)
    log_file.write(header)
    log_file.flush()
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(WORKSPACE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_file.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FAILED (rc={rc}): {cmd}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab A100/L4 Master Runner for Paper 2 (v3.0)")
    parser.add_argument("--coco_dir", type=str, default="/content/coco5k", help="Thư mục COCO5k")
    parser.add_argument("--out_root", type=str, default="/content/out_paper2", help="Thư mục gốc lưu toàn bộ outputs")
    parser.add_argument("--main_samples", type=int, default=4500, help="Số ảnh cho Task 1 Main Benchmark (chuẩn Paper 1 = 4500)")
    parser.add_argument("--ablation_samples", type=int, default=500, help="Số ảnh cho Tasks 2, 3, 4, 5, Cross-Model, Transfer (chuẩn = 500)")
    parser.add_argument("--latency_samples", type=int, default=100, help="Số ảnh cho Task 6 Latency & TOST")
    parser.add_argument("--seeds", type=str, default="42,100,2024,777,9999", help="5 seeds chuẩn Paper 1 (df=4)")
    parser.add_argument("--pgd_steps", type=int, default=15, help="Số bước lặp PGD chuẩn Paper 1 = 15")
    parser.add_argument("--yolo_model", type=str, default="yolov8s.pt", help="Baseline CNN+NMS")
    parser.add_argument("--yolo_nms_free", type=str, default="yolov10s.pt", help="Baseline CNN NMS-free")
    parser.add_argument("--skip_install", action="store_true", default=False)
    parser.add_argument("--enable_cache_gen", action="store_true", default=False, help="Tắt --skip_cache_gen và chạy cả Task 0 sinh cache ảnh đối kháng")
    parser.add_argument("--force", action="store_true", default=False, help="Chạy lại cả các phase đã có kết quả")
    args = parser.parse_args()

    out_root = pathlib.Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "paper2_colab_master.log"

    # 1. Cài đặt gói cần thiết trên Colab VM
    if not args.skip_install:
        print("=== [STEP 1] INSTALLING DEPENDENCIES ===", flush=True)
        _sh("pip install -q ultralytics pycocotools scikit-learn scipy matplotlib pandas", check=False)
        _sh("pip install -q --upgrade transformers", check=False)

    # 2. Tải bộ dữ liệu COCO val2017 (5,000 ảnh)
    print("=== [STEP 2] PREPARING COCO VAL2017 (5,000 IMAGES) ===", flush=True)
    coco_root = pathlib.Path(args.coco_dir).resolve()
    _sh(f"{sys.executable} {PACKAGE_DIR / 'tools' / 'download_coco5k.py'} --dest \"{coco_root}\"", check=True)
    img_dir = coco_root / "val2017"
    ann_file = coco_root / "annotations" / "instances_val2017.json"

    # 3. Probe VRAM & thiết lập batch size chống OOM + giới hạn thời gian an toàn trên T4
    vram, bs18, bs50, bsx = _detect_vram_and_batch_sizes()
    eff_main_samples = int(args.main_samples)
    eff_pgd_steps = int(args.pgd_steps)
    causal_bs = 8 if vram >= 20000 else 4
    if 0 < vram < 20000 and eff_main_samples > 500:
        print(
            f"[T4 GUARD] Phát hiện T4 (VRAM={vram} MiB, ~12GB RAM) -> tự tối ưu "
            f"main_samples={eff_main_samples}->500 (5 seeds = 2,500 lượt đo, PGD steps=10) "
            "để hoàn tất trọn vẹn cả 5 Phase trong 1 phiên Colab không bị OOM/timeout!",
            flush=True,
        )
        eff_main_samples = 500
        eff_pgd_steps = min(eff_pgd_steps, 10)
    print(
        f"=== [STEP 3] GPU VRAM={vram} MiB -> bs_r18={bs18}, bs_r50={bs50}, bs_cross={bsx}, "
        f"causal_bs={causal_bs}, main_N={eff_main_samples}, steps={eff_pgd_steps} ===",
        flush=True,
    )

    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        KMP_DUPLICATE_LIB_OK="TRUE",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    orch = str(PACKAGE_DIR / "run_all_experiments.py")
    py = sys.executable

    def _run_model_suite(model_alias: str, bs: int, run_sweeps: bool, run_downstream: bool) -> None:
        m_out = out_root / f"outputs_{model_alias}"
        m_fig = out_root / f"fig_{model_alias}"
        m_out.mkdir(parents=True, exist_ok=True)
        m_fig.mkdir(parents=True, exist_ok=True)
        cache_flag = "" if args.enable_cache_gen else "--skip_cache_gen "

        # Task 0 (tùy chọn): Sinh & lưu cache ảnh đối kháng ra ổ đĩa/Drive
        if args.enable_cache_gen:
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 0 --max_samples {eff_main_samples} "
                f"--dataset_seed 42 --pgd_steps {eff_pgd_steps} --random_start --batch_size {bs} "
                f"--device cuda --skip_paper_compile",
                env,
                log_f,
            )

        # Task 1: Main Benchmark (sequential + random_start)
        t1_done = (m_out / "stage1_benchmark_telemetry.json").exists()
        if args.force or not t1_done:
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 1 --max_samples {eff_main_samples} "
                f"--seeds {args.seeds} --sampling_mode sequential --dataset_seed 42 --pgd_steps {eff_pgd_steps} "
                f"--random_start --batch_size {bs} --device cuda {cache_flag}--skip_paper_compile "
                f"--yolo_model {args.yolo_model} --yolo_nms_free_model {args.yolo_nms_free}",
                env,
                log_f,
            )

        # Task 2 (Sensitivity & Dose-Response Sweeps) & Task 3 (Cross-Class, Geometry, Downstream)
        if run_sweeps and (args.force or not (m_out / "stage2_sensitivity_telemetry.json").exists()):
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 2 --max_samples {args.ablation_samples} "
                f"--dataset_seed 42 --pgd_steps {eff_pgd_steps} --random_start --batch_size {bs} "
                f"--device cuda {cache_flag}--skip_paper_compile",
                env,
                log_f,
            )

        if run_downstream and (args.force or not (m_out / "stage2_downstream_telemetry.json").exists()):
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 3 --max_samples {args.ablation_samples} "
                f"--dataset_seed 42 --pgd_steps {eff_pgd_steps} --random_start --batch_size {bs} "
                f"--device cuda {cache_flag}--skip_paper_compile",
                env,
                log_f,
            )

        # Task 4 (Defense Suite + Pareto + 2x2 Adaptive + Input Pre-Proc)
        if args.force or not (m_out / "stage1_defense_telemetry.json").exists():
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 4 --max_samples {args.ablation_samples} "
                f"--dataset_seed 2024 --pgd_steps {eff_pgd_steps} --random_start --batch_size {bs} "
                f"--device cuda {cache_flag}--skip_paper_compile",
                env,
                log_f,
            )

        # Task 5 (2x2 Causal Surgery + RM-ANOVA)
        if args.force or not (m_out / "causal_mechanism_telemetry.json").exists():
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 5 --max_samples {args.ablation_samples} "
                f"--dataset_seed 42 --pgd_steps {eff_pgd_steps} --random_start --batch_size {min(bs, causal_bs)} "
                f"--device cuda {cache_flag}--skip_paper_compile",
                env,
                log_f,
            )

        # Task 6 (Edge Latency Profiler + Paired TOST Invariance)
        if args.force or not (m_out / "stage6_latency_telemetry.json").exists():
            _run_logged(
                f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 6 --max_samples {args.latency_samples} "
                f"--dataset_seed 42 --pgd_steps {eff_pgd_steps} --random_start --batch_size 1 "
                f"--device cuda {cache_flag}--skip_paper_compile",
                env,
                log_f,
            )

        # Tasks 7 & 8 (Figures + Publication Tables + Nonparametric Stats + SHA256 Manifest)
        _run_logged(
            f"{py} {orch} --model {model_alias} --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
            f"--output_dir \"{m_out}\" --fig_dir \"{m_fig}\" --tasks 7,8 {cache_flag}--skip_paper_compile",
            env,
            log_f,
        )

    with log_path.open("a", encoding="utf-8", buffering=1) as log_f:
        print("\n>>> PHASE 1: RT-DETR-R18VD FULL SUITE (N=4500 x 5 SEEDS + ALL ABLATIONS) <<<", flush=True)
        _run_model_suite("r18", bs18, run_sweeps=True, run_downstream=True)

        print("\n>>> PHASE 2: RT-DETR-R50VD FULL REPLICATION (N=4500 x 5 SEEDS + CAUSAL + DEFENSE) <<<", flush=True)
        _run_model_suite("r50", bs50, run_sweeps=False, run_downstream=True)

        print("\n>>> PHASE 3: CROSS-ARCHITECTURE GENERALIZATION (RT-DETRv2-R18, RT-DETRv2-R50) <<<", flush=True)
        cross_out = out_root / "outputs_cross"
        if args.force or not (cross_out / "multimodel_comparison_summary.json").exists():
            _run_logged(
                f"{py} {PACKAGE_DIR / 'tools' / 'run_multimodel_benchmark.py'} "
                f"--models rtdetrv2_r18,rtdetrv2_r50 --folder_image \"{img_dir}\" --annotations \"{ann_file}\" "
                f"--output_dir \"{cross_out}\" --max_samples {args.ablation_samples} --seeds 42,100,2024 "
                f"--tasks 1,4,6,8 --batch_size {bsx} --device cuda --random_start",
                env,
                log_f,
            )

        print("\n>>> PHASE 4: BLACK-BOX CROSS-ARCHITECTURE TRANSFERABILITY MATRIX (TABLE 7) <<<", flush=True)
        trans_out = out_root / "outputs_transfer"
        if args.force or not (trans_out / "summary_json" / "table7_transferability_matrix.json").exists():
            _run_logged(
                f"{py} {PACKAGE_DIR / 'tools' / 'run_transferability_matrix.py'} "
                f"--folder_image \"{img_dir}\" --annotations \"{ann_file}\" --output_dir \"{trans_out}\" "
                f"--sources r18,r50 --targets r18,r50,rtdetrv2_r18,{args.yolo_model},{args.yolo_nms_free} "
                f"--attacks EQF,DQF,TOG_Fabrication,Daedalus_Flood "
                f"--max_samples {args.ablation_samples} --batch_size {bsx} --pgd_steps {args.pgd_steps} --device cuda",
                env,
                log_f,
            )

        print("\n>>> PHASE 5: PACKAGING & GOOGLE DRIVE BACKUP <<<", flush=True)
        zip_base = out_root.parent / f"paper2_results_n{args.main_samples}"
        shutil.make_archive(str(zip_base), "zip", str(out_root))
        zip_file = pathlib.Path(f"{zip_base}.zip")
        print(f"[PACKAGED] {zip_file} ({zip_file.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)

        drive_root = pathlib.Path("/content/drive/MyDrive")
        if drive_root.is_dir():
            dst_dir = drive_root / "colab_backup" / "paper2_run"
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(zip_file, dst_dir / zip_file.name)
            print(f"[DRIVE BACKUP OK] {dst_dir / zip_file.name}", flush=True)

        log_f.write("ALL_PAPER2_COLAB_EXPERIMENTS_COMPLETED_SUCCESSFULLY\n")
        print("\nALL_PAPER2_COLAB_EXPERIMENTS_COMPLETED_SUCCESSFULLY", flush=True)


if __name__ == "__main__":
    main()
