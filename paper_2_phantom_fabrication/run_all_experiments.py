# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.run_all_experiments
Mục đích: Master Orchestrator trung tâm điều phối toàn bộ 10 Task thực nghiệm khoa học của Paper 2
theo chuẩn template kiến trúc Paper 1 (Process Isolation + Strict Data Provenance + Zero Hardcode):
  - Task 0: Pre-generate Adversarial Cache (float32 Memmap, Zero-Collision)
  - Task 1: Multi-Seed Benchmark & Matched-Protocol Architecture Comparison (RT-DETR vs YOLOv8 / YOLOv10) -> Table 1
  - Task 2: Sensitivity Sweeps (Budget eps, PGD Steps T, Dose-Response K_bg) -> Table 2
  - Task 3: Cross-Class (5 classes), Concentric Geometry Telemetry & Downstream Proxies (ByteTrack + AEB) -> Table 3
  - Task 4: Comprehensive Defense Suite (8 Post-Proc + Pareto + 2x2 Adaptive + Input Pre-Proc) -> Table 4
  - Task 5: 2x2 Causal Surgery Factorial Intervention (Encoder Memory vs Query Selection + RM-ANOVA) -> Table 5
  - Task 6: Edge Latency Profiler & Paired TOST Timing Invariance -> Table 6
  - Task 7: Automated Scientific Vector Figures (PDF + PNG 300 DPI) -> Figures 1-6
  - Task 8: Strict-Provenance Publication Tables (.tex, .csv, .md) -> outputs/tables/
  - Task 9: Post-Run Scientific Pipeline (Nonparametric Stats, Report, Macros, Manifest, Audit, PDF, Pytest)
"""

import argparse
import hashlib
import json
import logging
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    ADV_CACHE_DIR,
    COHORT_SIZE,
    DATASET_SEED,
    DEFAULT_MULTI_SEEDS,
    DEFAULT_TARGET_CLASS,
    DQF_FAKE_QUERIES,
    EQF_FAKE_QUERIES,
    FIG_DIR,
    MODEL_NAME,
    OUTPUTS_DIR,
    PGD_NUM_STEPS,
    PGD_RESTARTS,
    RESULTS_DIR,
    SAMPLING_MODE,
    TELEMETRY_SCHEMA_VERSION,
    YOLO_MATCHED_FAKE_ANCHORS,
    get_model_tag,
    resolve_model_name,
    update_experiment_paths,
)
from paper_2_phantom_fabrication.utils.device import detect_hardware, setup_cpu_threads
from paper_2_phantom_fabrication.utils.io_helpers import compute_sha256_file, format_duration, save_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Paper2Orchestrator")


TASK_REGISTRY: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "Task 0: Pre-generate Adversarial Cache (float32 Zero-Collision)",
        "script": "experiments/tasks/task0_generate_adv_cache.py",
        "description": "Tiền sinh bộ nhớ đệm đối kháng float32 memmap gắn nhãn model_tag & k_fake",
    },
    1: {
        "name": "Task 1: Multi-Seed Benchmark & Matched-Protocol Comparison",
        "script": "experiments/tasks/task1_multiseed_benchmark.py",
        "description": "Đo đạc 3 seeds (RT-DETR vs YOLOv8 Localized/Dispersed & optional YOLOv10) + Two-Tier Stats",
    },
    2: {
        "name": "Task 2: Sensitivity & Dose-Response Sweeps (Table 2)",
        "script": "experiments/tasks/task2_sensitivity_sweeps.py",
        "description": "Quét ngân sách nhiễu eps, số bước lặp PGD T và Dose-Response K_bg (Zero Cache Collision)",
    },
    3: {
        "name": "Task 3: Cross-Class, Geometry Telemetry & Downstream Proxies",
        "script": "experiments/tasks/task3_downstream_impact.py",
        "description": "5 lớp an toàn, Concentric Geometry (Fig 2), ByteTrack MOT & AEB Phantom-Only (Table 3)",
    },
    4: {
        "name": "Task 4: Defense Suite, Pareto Frontier & 2x2 Adaptive Attack",
        "script": "experiments/tasks/task4_defense_evaluation.py",
        "description": "8 bộ lọc hậu xử lý công bằng, đường biên Pareto, 2x2 Adaptive (T=8 vs 30) & Input Pre-proc",
    },
    5: {
        "name": "Task 5: 2x2 Causal Surgery (Memory vs Query Decomposition)",
        "script": "experiments/tasks/task5_causal_mechanism.py",
        "description": "Phẫu thuật nhân quả 2x2 ghép cặp + Repeated-Measures ANOVA + Holm-Bonferroni (Table 5)",
    },
    6: {
        "name": "Task 6: Edge Latency Profiler & Paired TOST Invariance",
        "script": "experiments/tasks/task6_latency_profiler.py",
        "description": "Kiểm định Paired TOST Timing Invariance & Isolated Post-Processing Overhead (Table 6)",
    },
    7: {
        "name": "Task 7: Generate Scientific Vector Figures (Fig 1-6)",
        "script": "experiments/tasks/task7_generate_figures.py",
        "description": "Xuất tự động đồ thị PDF vector & PNG 300 DPI không hardcode",
    },
    8: {
        "name": "Task 8: Generate Publication Tables (.tex, .csv, .md)",
        "script": "experiments/tasks/task8_generate_tables.py",
        "description": "Sinh toàn bộ bảng xuất bản LaTeX/CSV/MD chuẩn Strict Provenance vào outputs/tables/",
    },
    9: {
        "name": "Task 9: Post-Run Scientific Pipeline (Report, Provenance, Audit, PDF)",
        "script": "experiments/tasks/task9_post_run_pipeline.py",
        "description": "Thống kê 2 tầng, Markdown Report, LaTeX macros, SHA256 Manifest, Audit, Build PDF & Pytest",
    },
}


def run_subtask(
    task_id: int,
    script_rel_path: str,
    cli_args: List[str],
    log_dir: Path,
) -> Tuple[int, float]:
    """Thực thi 1 Task trong tiến trình Python con biệt lập nhằm giải phóng VRAM/RAM tuyệt đối."""
    task_info = TASK_REGISTRY[task_id]
    script_path = (PACKAGE_DIR / script_rel_path).resolve()
    log_file = log_dir / f"task{task_id}_{Path(script_rel_path).stem}.log"
    cmd = [sys.executable, str(script_path)] + cli_args

    logger.info("=" * 80)
    logger.info(f"BẮT ĐẦU {task_info['name']}")
    logger.info(f"Mô tả: {task_info['description']}")
    logger.info(f"Lệnh : {' '.join(cmd)}")
    logger.info(f"Log  : {log_file}")
    logger.info("=" * 80)

    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(PACKAGE_DIR),
            env=dict(os.environ, PYTHONUNBUFFERED="1", KMP_DUPLICATE_LIB_OK="TRUE"),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        proc.wait()

    dur = time.perf_counter() - t0
    ret_code = int(proc.returncode)
    if ret_code != 0:
        logger.error(f"[LỖI] {task_info['name']} thất bại (mã thoát {ret_code}, sau {format_duration(dur)})")
    else:
        logger.info(f"[HOÀN TẤT] {task_info['name']} thành công sau {format_duration(dur)}")
    return ret_code, dur


def get_git_info() -> Dict[str, str]:
    commit, branch = "unknown", "unknown"
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(WORKSPACE_DIR))
        if c.returncode == 0:
            commit = c.stdout.strip()
        b = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, cwd=str(WORKSPACE_DIR))
        if b.returncode == 0:
            branch = b.stdout.strip()
    except Exception:
        pass
    return {"commit": commit, "branch": branch}


def _collect_repro_metadata(args: argparse.Namespace, hw_info: Dict[str, Any], resolved_model: str) -> Dict[str, Any]:
    """Thu thập đầy đủ siêu dữ liệu tái lập khoa học chuẩn Paper 1."""
    git_info = get_git_info()
    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": "Paper 2 Strict-Provenance Empirical Suite (Paper 1 Template)",
        "model_name": resolved_model,
        "model_tag": get_model_tag(resolved_model),
        "git_commit": git_info["commit"],
        "git_branch": git_info["branch"],
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "hardware": hw_info,
        "cli_arguments": vars(args),
        "provenance_statement": (
            "100% authentic empirical telemetry with Two-Tier nonparametric statistics, "
            "SHA256 data provenance manifest, and strictly zero hardcoded fallback metrics."
        ),
    }


def _save_cohort_manifest(
    folder_image: str,
    annotations: Optional[str],
    n_samples: int,
    seed: int,
    outputs_dir: Path,
) -> Optional[Path]:
    """Khóa danh sách image_ids của cohort kèm SHA256 (chuẩn Paper 1 `_save_cohort_manifest`)."""
    if not folder_image or not Path(folder_image).exists():
        return None
    try:
        from paper_2_phantom_fabrication.core.coco_gt import discover_coco_annotations, load_flexible_coco_cohort
        ann_file = discover_coco_annotations(Path(folder_image), annotations)
        cohort = load_flexible_coco_cohort(
            image_folder=folder_image,
            annotations_path=ann_file,
            n_samples=n_samples,
            seed=seed,
            preload_images=False,
        )
        image_ids = [int(i) for i in cohort["image_ids"]]
        ids_sha = hashlib.sha256(json.dumps(image_ids).encode("utf-8")).hexdigest()
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "image_folder": str(Path(folder_image).resolve()),
            "annotations_file": str(Path(cohort["ann_file"]).resolve()),
            "annotations_sha256": compute_sha256_file(Path(cohort["ann_file"])),
            "dataset_seed": int(seed),
            "n_images": len(image_ids),
            "image_ids_sha256": ids_sha,
            "image_ids": image_ids,
        }
        out_path = outputs_dir / "cohort_image_ids.json"
        save_json(manifest, out_path)
        logger.info(f"[COHORT LOCK] Đã khóa {len(image_ids)} image_ids (sha256={ids_sha[:12]}...) tại: {out_path}")
        return out_path
    except Exception as exc:
        logger.warning(f"Không thể khóa cohort_image_ids.json: {exc}")
        return None


def build_unified_telemetry(outputs_dir: Path, repro_meta: Dict[str, Any]) -> Path:
    """Tổng hợp toàn bộ kết quả từ các Task 1..6 thành `paper2_complete_telemetry.json` hợp nhất."""
    t1_file = outputs_dir / "stage1_benchmark_telemetry.json"
    t2_file = outputs_dir / "stage2_sensitivity_telemetry.json"
    t3_file = outputs_dir / "stage2_downstream_telemetry.json"
    t4_file = outputs_dir / "stage1_defense_telemetry.json"
    t5_file = outputs_dir / "causal_mechanism_telemetry.json"
    t6_file = outputs_dir / "stage6_latency_telemetry.json"

    out_unified = outputs_dir / "paper2_complete_telemetry.json"
    # Nếu chạy --sync_only và không có các file stage mới, bảo toàn file unified hiện có
    if out_unified.exists() and not any(f.exists() for f in (t1_file, t2_file, t3_file, t4_file, t5_file, t6_file)):
        return out_unified

    unified: Dict[str, Any] = {}
    if out_unified.exists():
        try:
            with out_unified.open("r", encoding="utf-8") as f:
                unified = json.load(f)
        except Exception:
            unified = {}

    unified["metadata"] = {**unified.get("metadata", {}), **repro_meta, "status": "completed"}

    if t1_file.exists():
        with t1_file.open("r", encoding="utf-8") as f:
            t1_data = json.load(f)
        t1_bench = t1_data.get("stage1_benchmark", t1_data)
        unified["stage1_benchmark"] = t1_bench
        unified["table1_benchmarks"] = t1_bench
        if "table4_defenses" in t1_data:
            unified["table4_defenses"] = t1_data["table4_defenses"]
        elif "defenses_aggregated" in t1_data:
            unified["table4_defenses"] = t1_data["defenses_aggregated"]

    if t2_file.exists():
        with t2_file.open("r", encoding="utf-8") as f:
            t2_data = json.load(f)
        t2_sweep = t2_data.get("sensitivity_sweeps", t2_data)
        unified["sensitivity_sweeps"] = t2_sweep
        unified["table2_sensitivity"] = t2_sweep
        unified["table2_budget_and_iterations"] = t2_sweep

    if t3_file.exists():
        with t3_file.open("r", encoding="utf-8") as f:
            t3_data = json.load(f)
        t3_down = t3_data.get("downstream_and_figures", t3_data)
        unified["downstream_and_figures"] = t3_down
        unified["table3_downstream"] = t3_data

    if t4_file.exists():
        with t4_file.open("r", encoding="utf-8") as f:
            t4_data = json.load(f)
        unified["defense_evaluation"] = t4_data
        unified["stage1_defense"] = t4_data
        if isinstance(t4_data, dict) and "post_processing_defenses" in t4_data:
            unified["table4_defenses"] = t4_data["post_processing_defenses"]
            if "pareto_sweeps" in t4_data:
                unified["pareto_sweeps"] = t4_data["pareto_sweeps"]
        elif "table4_defenses" not in unified and isinstance(t4_data, list):
            unified["table4_defenses"] = t4_data

    if t5_file.exists():
        with t5_file.open("r", encoding="utf-8") as f:
            unified["causal_mechanism"] = json.load(f)

    if t6_file.exists():
        with t6_file.open("r", encoding="utf-8") as f:
            unified["latency_profile"] = json.load(f)

    save_json(unified, out_unified)
    if outputs_dir.resolve() == OUTPUTS_DIR.resolve():
        save_json(unified, RESULTS_DIR / "paper2_complete_telemetry.json")
    return out_unified


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Master Orchestrator - Paper 2 Empirical Experiment Suite (Tasks 0..9, Paper 1 Standard)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--folder_image", type=str, default="", help="Đường dẫn thư mục ảnh COCO (e.g. val2017)")
    parser.add_argument("--annotations", type=str, default="", help="Đường dẫn file annotations COCO JSON")
    parser.add_argument("--model", type=str, default=str(MODEL_NAME), help="Kiến trúc RT-DETR ('r18', 'r50', 'r101', 'rtdetrv2_r18', ...)")
    parser.add_argument("--yolo_model", type=str, default="", help="Đường dẫn checkpoint YOLOv8 tùy chỉnh")
    parser.add_argument("--yolo_nms_free_model", type=str, default="", help="Đường dẫn checkpoint YOLOv10 (NMS-free CNN) tùy chọn")
    parser.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,7,8,9", help="Danh sách task ID (e.g. '0,1,2,3,4,5,6,7,8,9' hoặc 'all')")
    parser.add_argument("--sync_only", action="store_true", default=False, help="Chỉ chạy hậu xử lý: Tasks 7 (Figures), 8 (Tables) và 9 (Post-Run)")
    parser.add_argument("--quick_mode", action="store_true", default=False, help="Chế độ chạy nhanh smoke test (N=10 ảnh, 2 seeds)")
    parser.add_argument("--skip_paper_compile", action="store_true", default=False, help="Bỏ qua biên dịch pdflatex")
    parser.add_argument("--num_images", type=int, default=0, help="Số ảnh giới hạn (0 = mặc định cohort 300)")
    parser.add_argument("--max_samples", type=int, default=None, help="Alias cho --num_images (đồng bộ CLI Paper 1)")
    parser.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_MULTI_SEEDS)), help="Danh sách seeds cho Task 1")
    parser.add_argument("--sampling_mode", type=str, default=SAMPLING_MODE, choices=["sequential", "random"], help="Chế độ chọn mẫu")
    parser.add_argument("--dataset_seed", type=int, default=DATASET_SEED, help="Seed cố định lấy mẫu COCO")
    parser.add_argument("--pgd_steps", type=int, default=PGD_NUM_STEPS, help="Số bước lặp PGD")
    parser.add_argument("--pgd_restarts", type=int, default=PGD_RESTARTS, help="Số lần restart PGD")
    parser.add_argument("--random_start", action="store_true", default=False, help="Bật khởi tạo nhiễu ngẫu nhiên đều U(-eps, +eps)")
    parser.add_argument("--target_class", type=int, default=DEFAULT_TARGET_CLASS, help="Lớp COCO mục tiêu (1=bicycle)")
    parser.add_argument("--k_fake_eqf", type=int, default=EQF_FAKE_QUERIES, help="Số background anchors EQF")
    parser.add_argument("--k_fake_dqf", type=int, default=DQF_FAKE_QUERIES, help="Số inactive queries DQF")
    parser.add_argument("--k_fake_yolo", type=int, default=YOLO_MATCHED_FAKE_ANCHORS, help="Số grid cells YOLO matched-protocol")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị: auto, cuda, cpu")
    parser.add_argument("--batch_size", type=int, default=0, help="Batch size (0 = auto)")
    parser.add_argument("--threads", type=int, default=4, help="Số luồng CPU")
    parser.add_argument("--cache_dir", type=str, default=str(ADV_CACHE_DIR), help="Thư mục bộ nhớ đệm đối kháng")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục lưu outputs")
    parser.add_argument("--fig_dir", type=str, default=str(FIG_DIR), help="Thư mục xuất figures")
    parser.add_argument("--skip_cache_gen", action="store_true", default=False, help="Bỏ qua sinh cache -> On-The-Fly VRAM streaming")
    parser.add_argument("--force_recompute", action="store_true", default=False, help="Bắt buộc tính toán lại từ đầu")
    args = parser.parse_args()

    resolved_model = resolve_model_name(args.model)
    eff_num_images = int(args.max_samples) if (args.max_samples is not None and args.max_samples > 0) else int(args.num_images)
    if args.quick_mode:
        eff_num_images = 10
        args.seeds = "42,123"
    elif eff_num_images <= 0:
        eff_num_images = COHORT_SIZE

    if not args.sync_only and not args.folder_image:
        for cand in (Path("data/coco5k/val2017"), Path("../data/coco5k/val2017"), WORKSPACE_DIR / "coco5k" / "val2017"):
            if cand.exists():
                args.folder_image = str(cand)
                break
        if not args.folder_image:
            parser.error("Thiếu tham số bắt buộc --folder_image (trừ khi chạy ở chế độ --sync_only)!")

    out_dir = Path(args.output_dir).resolve()
    fig_dir = Path(args.fig_dir).resolve()
    cache_path = Path(args.cache_dir).resolve()
    update_experiment_paths(
        folder_image=args.folder_image or None,
        annotations=args.annotations or None,
        output_dir=out_dir,
        cache_dir=cache_path,
        fig_dir=fig_dir,
        model=resolved_model,
        pgd_steps=args.pgd_steps,
        sampling_mode=args.sampling_mode,
        dataset_seed=args.dataset_seed,
        pgd_restarts=args.pgd_restarts,
        pgd_random_start=args.random_start,
    )
    setup_cpu_threads(args.threads)
    hw_info = detect_hardware(args.device)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Xác định danh sách task cần chạy
    if args.sync_only:
        selected_tasks = [7, 8, 9]
        logger.info("Chế độ --sync_only: Thực thi Tasks 7 (Figures), 8 (Tables) và 9 (Post-Run Pipeline).")
    elif args.tasks.strip().lower() == "all":
        selected_tasks = sorted(TASK_REGISTRY.keys())
    else:
        selected_tasks = sorted(int(t.strip()) for t in args.tasks.split(",") if t.strip())

    # Disk Guard tự động (chuẩn Paper 1)
    for tmp_f in cache_path.glob("tmp_*"):
        try:
            tmp_f.unlink()
        except Exception:
            pass
    init_free_gb = shutil.disk_usage(cache_path).free / (1024 ** 3)
    if init_free_gb < 12.0 and not args.skip_cache_gen and 0 in selected_tasks:
        logger.warning(
            f"[DISK GUARD] Ổ đĩa trống ({init_free_gb:.2f} GB < 12 GB) -> "
            "Tự động kích hoạt --skip_cache_gen (On-The-Fly GPU VRAM streaming)."
        )
        args.skip_cache_gen = True

    if args.skip_cache_gen and 0 in selected_tasks:
        selected_tasks.remove(0)
        logger.info("Bỏ qua Task 0 (Pre-generate Cache) -> Chạy On-The-Fly GPU VRAM streaming (0 GB đĩa).")

    repro_meta = _collect_repro_metadata(args, hw_info, resolved_model)

    print("=" * 80)
    print(" KHỞI ĐỘNG HỆ THỐNG ĐIỀU PHỐI THỰC NGHIỆM PAPER 2 (MASTER ORCHESTRATOR v3.0)")
    print(f" Mô hình RT-DETR  : {resolved_model} (tag={get_model_tag(resolved_model)})")
    print(f" Thư mục ảnh COCO : {args.folder_image or '(sync_only)'}")
    print(f" Thiết bị         : {hw_info['primary_device']} ({hw_info.get('num_gpus', 0)} GPUs)")
    print(f" Danh sách Tasks  : {selected_tasks} | N={eff_num_images} | Seeds={args.seeds}")
    print(f" Dung lượng đĩa   : {init_free_gb:.2f} GB khả dụng")
    print(f" Thư mục Output   : {out_dir}")
    print("=" * 80)

    if not args.sync_only and args.folder_image:
        _save_cohort_manifest(args.folder_image, args.annotations or None, eff_num_images, args.dataset_seed, out_dir)

    common_args: List[str] = [
        "--model", resolved_model,
        "--num_images", str(eff_num_images),
        "--device", str(args.device),
        "--batch_size", str(args.batch_size),
        "--threads", str(args.threads),
        "--sampling_mode", str(args.sampling_mode),
        "--dataset_seed", str(args.dataset_seed),
        "--pgd_steps", str(args.pgd_steps),
        "--pgd_restarts", str(args.pgd_restarts),
        "--target_class", str(args.target_class),
        "--k_fake_eqf", str(args.k_fake_eqf),
        "--k_fake_dqf", str(args.k_fake_dqf),
        "--k_fake_yolo", str(args.k_fake_yolo),
        "--cache_dir", str(cache_path),
        "--output_dir", str(out_dir),
    ]
    if args.folder_image:
        common_args.extend(["--folder_image", str(Path(args.folder_image).resolve())])
    if args.annotations:
        common_args.extend(["--annotations", str(Path(args.annotations).resolve())])
    if args.yolo_model:
        common_args.extend(["--yolo_model", str(args.yolo_model)])
    if args.yolo_nms_free_model:
        common_args.extend(["--yolo_nms_free_model", str(args.yolo_nms_free_model)])
    if args.random_start:
        common_args.append("--random_start")
    if args.skip_cache_gen:
        common_args.append("--skip_cache_gen")
    if args.force_recompute:
        common_args.append("--force_recompute")

    total_start = time.perf_counter()
    task_manifest: List[Dict[str, Any]] = []
    unified_built = False

    for tid in selected_tasks:
        if tid not in TASK_REGISTRY:
            logger.warning(f"Bỏ qua task ID không hợp lệ: {tid}")
            continue

        # Hợp nhất telemetry & tính thống kê 2 tầng trước khi vào nhóm hậu xử lý (Task 7/8/9)
        if tid >= 7 and not unified_built:
            build_unified_telemetry(out_dir, repro_meta)
            nonparam_script = PACKAGE_DIR / "tools" / "compute_nonparametric_statistics.py"
            if nonparam_script.exists():
                subprocess.run(
                    [sys.executable, str(nonparam_script), "--output_dir", str(out_dir)],
                    cwd=str(PACKAGE_DIR),
                    check=False,
                )
            unified_built = True

        task_cli = list(common_args)
        if tid == 1:
            task_cli.extend(["--seeds", args.seeds])
        elif tid == 7:
            task_cli.extend(["--fig_dir", str(fig_dir)])
        elif tid == 9:
            task_cli.extend(["--expected_pages", "24"])
            if args.skip_paper_compile:
                task_cli.append("--skip_paper_compile")

        ret_code, dur = run_subtask(
            task_id=tid,
            script_rel_path=TASK_REGISTRY[tid]["script"],
            cli_args=task_cli,
            log_dir=log_dir,
        )
        task_manifest.append({
            "task_id": tid,
            "name": TASK_REGISTRY[tid]["name"],
            "return_code": ret_code,
            "duration_seconds": round(dur, 2),
            "status": "SUCCESS" if ret_code == 0 else "FAILED",
        })
        if ret_code != 0:
            logger.error(f"DỪNG TIẾN TRÌNH: Task {tid} gặp sự cố không thể tiếp tục.")
            break

    unified_json = build_unified_telemetry(out_dir, repro_meta)

    # Luôn cập nhật Data Provenance Manifest SHA256 ở cuối chuỗi
    prov_script = PACKAGE_DIR / "tools" / "generate_data_provenance_manifest.py"
    if prov_script.exists():
        subprocess.run(
            [sys.executable, str(prov_script), "--output_dir", str(out_dir)],
            cwd=str(PACKAGE_DIR),
            check=False,
        )

    total_elapsed = time.perf_counter() - total_start
    manifest_payload = {
        **repro_meta,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "dataset": {
            "image_folder": str(Path(args.folder_image).resolve()) if args.folder_image else "",
            "annotations": str(Path(args.annotations).resolve()) if args.annotations else "auto_discovered",
            "num_images_effective": eff_num_images,
            "seeds": [int(s.strip()) for s in args.seeds.split(",") if s.strip()],
        },
        "tasks": task_manifest,
        "unified_telemetry": str(unified_json),
        "checksums": {
            "unified_telemetry_sha256": compute_sha256_file(unified_json),
            "stage1_benchmark_sha256": compute_sha256_file(out_dir / "stage1_benchmark_telemetry.json"),
            "stage2_sensitivity_sha256": compute_sha256_file(out_dir / "stage2_sensitivity_telemetry.json"),
            "stage2_downstream_sha256": compute_sha256_file(out_dir / "stage2_downstream_telemetry.json"),
            "stage1_defense_sha256": compute_sha256_file(out_dir / "stage1_defense_telemetry.json"),
            "causal_mechanism_sha256": compute_sha256_file(out_dir / "causal_mechanism_telemetry.json"),
            "stage6_latency_sha256": compute_sha256_file(out_dir / "stage6_latency_telemetry.json"),
        },
    }
    save_json(manifest_payload, out_dir / "final_experiment_manifest.json")
    save_json(manifest_payload, out_dir / "execution_manifest.json")

    print("\n" + "=" * 80)
    print(" BẢNG TỔNG KẾT THỰC THI THỰC NGHIỆM PAPER 2 (10-TASK SUITE)")
    print("=" * 80)
    print(f" {'Task':<6} | {'Tên Nhiệm Vụ':<50} | {'Thời Lượng':<10} | {'Trạng Thái'}")
    print("-" * 80)
    for m in task_manifest:
        status_str = "[OK]" if m["status"] == "SUCCESS" else "[LỖI]"
        print(f" {m['task_id']:<6} | {m['name'][:50]:<50} | {format_duration(m['duration_seconds']):<10} | {status_str}")
    print("-" * 80)
    print(f" Tổng thời gian : {format_duration(total_elapsed)}")
    print(f" File Telemetry : {unified_json}")
    print(f" Manifest Log   : {out_dir / 'final_experiment_manifest.json'}")
    print("=" * 80)

    if any(m["status"] == "FAILED" for m in task_manifest):
        logger.error("[THỰC NGHIỆM THẤT BẠI] Tiến trình dừng lại do có Task gặp sự cố.")
        sys.exit(1)


if __name__ == "__main__":
    main()
