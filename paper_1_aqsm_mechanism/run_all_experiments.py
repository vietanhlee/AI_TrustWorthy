# -*- coding: utf-8 -*-
"""
Module: paper_1_aqsm_mechanism.run_all_experiments
Mục đích: Trình điều phối thực nghiệm toàn diện duy nhất (Master Experiment Orchestrator)
cho Paper 1: Mechanistic Breakdown of Dynamic Query Selection (RT-DETR).

Thực thi khép kín toàn bộ chuỗi thực nghiệm:
  Task 0: Sinh bộ nhớ đệm đối kháng chuẩn Native 640x640 (AQSM, Vanishing, Task PGD).
  Task 1: Phẫu thuật can thiệp nhân quả 2x2 Factorial Tensor-Swap -> Table 3, Table 4, Figure 4.
  Task 2: Động lực học Encoder Memory & Query Selection Perturbation -> Table 5, Table 6, Figure 3, Figure 5.
  Task 3: Telemetry Deformable Attention (Entropy, FG Spatial Hit, Drift) -> Table 7, Figure 6.
  Task 4: Kiểm chứng tính đặc hiệu không gian & Bác bỏ Tautology -> Table 8.
  Task 5: Quét ngân sách đối kháng Matched-Budget L_inf Sweep -> Table 9, Figure 7.
  Task 6: Đo đạc độ trễ phần cứng tự động theo thiết bị (Hardware Latency Telemetry) -> Table 10.
  Task 8: Đánh giá hệ thống phòng thủ Encoder Selection Monitor (ESM) & Adaptive PGD -> Table 11, Figure 8/9.
  Task 7: Tự động kết xuất toàn bộ biểu đồ vector xuất bản chuẩn Elsevier EAAI (PDF & PNG).

Đặc tính chuẩn công nghiệp (Production Standards):
  - Chạy linh hoạt trên toàn bộ ảnh COCO val2017 (N=5,000 ảnh) hoặc tập con bất kỳ thông qua `--folder_image` hoặc `--max_samples`.
  - Quản lý bộ nhớ hoàn hảo: Giải phóng VRAM/RAM giữa các giai đoạn thông qua subprocess isolation.
  - Áp dụng cấu trúc TASK_REGISTRY module hóa cao, dễ bảo trì, mở rộng.
  - Không hardcode, không làm giả số liệu; xuất đầy đủ context trong JSON/CSV để điền vào bài báo.
"""

import argparse
import hashlib
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.experiments.config import (
    ADV_CACHE_DIR,
    COCO_ANN_FILE,
    COCO_VAL_DIR,
    COHORT_SIZE,
    DEFAULT_MULTI_SEEDS,
    DISJOINT_CAL_SIZE,
    FIG_DIR,
    LOGS_DIR,
    MODEL_NAME,
    OUTPUTS_DIR,
    detect_hardware_environment,
    resolve_model_name,
    update_experiment_paths,
)
from paper_1_aqsm_mechanism.utils.io_helpers import format_duration, save_json


def run_subtask(
    script_path: Path,
    args_list: List[str],
    task_name: str,
    log_file: Optional[Path] = None,
) -> float:
    """
    Thực thi một subtask độc lập qua subprocess nhằm cách ly hoàn toàn bộ nhớ RAM/VRAM.
    """
    print("\n" + "=" * 80)
    print(f" >>> [BẮT ĐẦU] {task_name}")
    print(f" Lệnh: {sys.executable} {script_path.name} {' '.join(args_list)}")
    print("=" * 80)

    cmd = [sys.executable, str(script_path)] + args_list
    t0 = time.time()

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f_log:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f_log.write(line)
            proc.wait()
            ret_code = proc.returncode
    else:
        res = subprocess.run(cmd)
        ret_code = res.returncode

    elapsed = time.time() - t0
    if ret_code != 0:
        err_tail = ""
        if log_file and log_file.exists():
            try:
                with open(log_file, "r", encoding="utf-8", errors="replace") as f_check:
                    lines = f_check.readlines()
                    err_tail = "".join(lines[-25:])
            except Exception:
                pass
        err_msg = f"Task thất bại với mã lỗi {ret_code}: {task_name}"
        if err_tail.strip():
            err_msg += f"\n\n[TRÍCH XUẤT 25 DÒNG CUỐI TỪ NHẬT KÝ LOG: {log_file.name}]:\n{err_tail}"
        raise RuntimeError(err_msg)

    print(f"\n >>> [HOÀN THÀNH] {task_name} trong {format_duration(elapsed)} ({elapsed:.2f}s)")
    return elapsed


def _build_task_registry(
    base_dir: Path,
    args: argparse.Namespace,
    common_args: List[str],
) -> Dict[int, Dict[str, Any]]:
    """
    Đăng ký danh mục các Task thực nghiệm chuẩn hóa.
    """
    tasks_dir = base_dir / "experiments" / "tasks"
    logs_dir = Path(args.output_dir) / "logs"

    # Task 0 args
    def build_task0_args() -> List[str]:
        t0_args = [
            "--folder_image", str(args.folder_image),
            "--annotations", str(args.annotations),
            "--cache_dir", str(args.cache_dir),
            "--steps", str(args.pgd_steps),
            "--threads", str(args.threads),
            "--device", str(args.device),
            "--pgd_restarts", str(getattr(args, "pgd_restarts", 1)),
            "--sampling_mode", str(getattr(args, "sampling_mode", "sequential")),
            "--dataset_seed", str(getattr(args, "dataset_seed", 42)),
        ]
        if getattr(args, "legacy_low_eps_steps", False):
            t0_args.append("--legacy_low_eps_steps")
        if args.include_sweep:
            t0_args.append("--include_sweep")
        if args.batch_size is not None:
            t0_args.extend(["--batch_size", str(args.batch_size)])
        if args.force_recompute:
            t0_args.append("--force_recompute")
        if args.max_samples is not None:
            t0_args.extend(["--max_samples", str(args.max_samples)])
        if getattr(args, "model", None) is not None:
            t0_args.extend(["--model", str(args.model)])
        return t0_args

    # Task 6 args
    def build_task6_args() -> List[str]:
        n_runs_val = str(args.max_samples) if (args.max_samples is not None and int(args.max_samples) > 0) else "300"
        t6_args = [
            "--folder_image", str(args.folder_image),
            "--annotations", str(args.annotations),
            "--output_dir", str(args.output_dir),
            "--threads", str(args.threads),
            "--device", str(args.device),
            "--n_runs", n_runs_val,
            "--latency_images", str(getattr(args, "latency_images", 50)),
            "--cnn_baseline", str(getattr(args, "cnn_baseline", "retinanet")),
            "--sampling_mode", str(getattr(args, "sampling_mode", "sequential")),
            "--dataset_seed", str(getattr(args, "dataset_seed", 42)),
        ]
        if getattr(args, "model", None) is not None:
            t6_args.extend(["--model", str(args.model)])
        return t6_args

    # Task 7 args
    def build_task7_args() -> List[str]:
        return [
            "--output_dir", str(args.output_dir),
            "--fig_dir", str(args.fig_dir),
        ]

    # Task 5 args (Multi-Family Unsaturated Matched-Budget Sweep)
    def build_task5_args() -> List[str]:
        t5_args = list(common_args)
        if getattr(args, "fig_dir", None):
            t5_args.extend(["--fig_dir", str(args.fig_dir)])
        if getattr(args, "sweep_epsilons", None):
            t5_args.extend(["--epsilons", str(args.sweep_epsilons)])
        if getattr(args, "sweep_max_samples", None) is not None and int(args.sweep_max_samples) > 0:
            t5_args.extend(["--sweep_max_samples", str(args.sweep_max_samples)])
        if getattr(args, "sweep_pgd_steps", None) is not None and int(args.sweep_pgd_steps) > 0:
            t5_args.extend(["--pgd_steps", str(args.sweep_pgd_steps)])
        if getattr(args, "core_attacks_only", False):
            t5_args.append("--core_attacks_only")
        return t5_args

    # Task 8 args
    def build_task8_args() -> List[str]:
        t8_args = list(common_args)
        t8_args.extend(["--n_cal_disjoint", str(getattr(args, "n_cal_disjoint", DISJOINT_CAL_SIZE))])
        if getattr(args, "run_sqa_ablation", False):
            t8_args.append("--run_sqa_ablation")
        return t8_args

    # Task 9 args
    def build_task9_args() -> List[str]:
        return [
            "--output_dir", str(args.output_dir),
            "--tables_dir", str(Path(args.output_dir) / "tables"),
            "--verify_tex",
        ]

    # Task 4 args (Controlled Spatial Misrouting)
    def build_task4_args() -> List[str]:
        t4_args = list(common_args)
        if getattr(args, "seeds", None):
            t4_args.extend(["--seeds", str(args.seeds)])
        return t4_args

    # Task 10 args (Multi-seed AQSM stability)
    def build_task10_args() -> List[str]:
        t10_args = list(common_args)
        t10_args.extend(["--pgd_steps", str(args.pgd_steps)])
        if getattr(args, "seeds", None):
            t10_args.extend(["--seeds", str(args.seeds)])
        return t10_args

    # Task 11 args (Loss Ablation, Gaussian Control, Encoder Attention [27] & Pooled Bootstrap CI)
    def build_task11_args() -> List[str]:
        t11_args = list(common_args)
        t11_args.extend(["--pgd_steps", str(args.pgd_steps)])
        t11_args.extend(["--n_boot", str(getattr(args, "n_boot", 1000))])
        if getattr(args, "run_mem_penalty_sweep", False):
            t11_args.append("--run_mem_penalty_sweep")
        if getattr(args, "run_pgd_convergence", False):
            t11_args.append("--run_pgd_convergence")
            t11_args.extend(["--convergence_samples", str(getattr(args, "convergence_samples", 60))])
        return t11_args

    return {
        0: {
            "name": "Task 0 (Cache Gen)",
            "title": "Task 0: Adversarial Cache Generation (Native 640x640)",
            "script": base_dir / "experiments" / "generate_adv_cache_640.py",
            "args_builder": build_task0_args,
            "log_file": logs_dir / "task0_cache_generation.log",
            "skip_condition": lambda: args.skip_cache_gen,
        },
        1: {
            "name": "Task 1 (Causal Surgery)",
            "title": "Task 1: Causal Surgery 2x2 Factorial Swap (Table 3, Table 4, Figure 4)",
            "script": tasks_dir / "task1_causal_surgery.py",
            "args_builder": lambda: list(common_args),
            "log_file": logs_dir / "task1_causal_surgery.log",
        },
        2: {
            "name": "Task 2 (Encoder Dynamics)",
            "title": "Task 2: Encoder Memory & Query Selection Dynamics (Table 5, Table 6)",
            "script": tasks_dir / "task2_encoder_query_dynamics.py",
            "args_builder": lambda: list(common_args),
            "log_file": logs_dir / "task2_encoder_query_dynamics.log",
        },
        3: {
            "name": "Task 3 (Attention Telemetry)",
            "title": "Task 3: Deformable Attention Telemetry (Table 7, Figure 6)",
            "script": tasks_dir / "task3_deformable_telemetry.py",
            "args_builder": lambda: list(common_args),
            "log_file": logs_dir / "task3_deformable_telemetry.log",
        },
        4: {
            "name": "Task 4 (Tautology Refutation)",
            "title": "Task 4: Controlled Spatial Misrouting & Tautology Refutation (Table 8)",
            "script": tasks_dir / "task4_controlled_misrouting.py",
            "args_builder": build_task4_args,
            "log_file": logs_dir / "task4_controlled_misrouting.log",
        },
        5: {
            "name": "Task 5 (Matched Sweep)",
            "title": "Task 5: Multi-Family Unsaturated Matched-Budget Sweep (Table 9)",
            "script": tasks_dir / "task5_matched_sweep.py",
            "args_builder": build_task5_args,
            "log_file": logs_dir / "task5_matched_sweep.log",
        },
        6: {
            "name": "Task 6 (Latency Profiler)",
            "title": "Task 6: Hardware Execution Latency Profiler (Table 10)",
            "script": tasks_dir / "task6_latency_profiler.py",
            "args_builder": build_task6_args,
            "log_file": logs_dir / "task6_latency_profiler.log",
        },
        8: {
            "name": "Task 8 (Defense Evaluation)",
            "title": "Task 8: Empirical Defense ESM & Adaptive Evasion Evaluation (Table 11, Figure 9)",
            "script": tasks_dir / "task8_defense_evaluation.py",
            "args_builder": build_task8_args,
            "log_file": logs_dir / "task8_defense_evaluation.log",
        },
        7: {
            "name": "Task 7 (Figure Generation)",
            "title": "Task 7: Generate Publication Figures (PDF/PNG Vector Graphics)",
            "script": tasks_dir / "task7_generate_figures.py",
            "args_builder": build_task7_args,
            "log_file": logs_dir / "task7_generate_figures.log",
        },
        9: {
            "name": "Task 9 (Table Generation)",
            "title": "Task 9: Generate Publication Tables (LaTeX snippets, Markdown, CSV)",
            "script": tasks_dir / "task9_generate_tables.py",
            "args_builder": build_task9_args,
            "log_file": logs_dir / "task9_generate_tables.log",
        },
        10: {
            "name": "Task 10 (Multi-Seed AQSM)",
            "title": "Task 10: Multi-Seed AQSM Stability Benchmark (Table 12)",
            "script": tasks_dir / "task10_multiseed_stability.py",
            "args_builder": build_task10_args,
            "log_file": logs_dir / "task10_multiseed_stability.log",
        },
        11: {
            "name": "Task 11 (Ablation & Baselines)",
            "title": "Task 11: Tripartite Loss Ablation, Gaussian Noise, Attention [27] & Pooled CI",
            "script": tasks_dir / "task11_ablation_and_baselines.py",
            "args_builder": build_task11_args,
            "log_file": logs_dir / "task11_ablation_and_baselines.log",
        },
    }


def _save_cohort_manifest(
    folder_image: Path,
    max_samples: Optional[int],
    sampling_mode: str,
    dataset_seed: int,
    summary_dir: Path,
) -> Dict[str, Any]:
    """Lưu danh sách ID ảnh chính xác của cohort phục vụ đối chứng tái lập."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_paths = sorted([p for p in folder_image.iterdir() if p.suffix.lower() in valid_exts]) if folder_image.is_dir() else []
    total_avail = len(all_paths)
    if max_samples is not None and int(max_samples) > 0:
        n_pick = min(int(max_samples), total_avail)
        if sampling_mode == "random" and n_pick < total_avail:
            rng_ds = np.random.Generator(np.random.PCG64(int(dataset_seed)))
            chosen_idx = sorted(rng_ds.choice(total_avail, size=n_pick, replace=False).tolist())
            selected_paths = [all_paths[idx] for idx in chosen_idx]
        else:
            selected_paths = all_paths[:n_pick]
    else:
        selected_paths = all_paths

    selected_names = [p.name for p in selected_paths]
    selected_ids: List[int] = []
    for p in selected_paths:
        try:
            selected_ids.append(int(p.stem))
        except ValueError:
            continue
    digest = hashlib.sha256(",".join(selected_names).encode("utf-8")).hexdigest()
    cohort_info = {
        "sampling_mode": sampling_mode,
        "dataset_seed": int(dataset_seed),
        "total_available": total_avail,
        "n_selected": len(selected_names),
        "cohort_sha256": digest,
        "image_ids": selected_ids,
        "file_names_sample": selected_names[:10],
    }
    summary_dir.mkdir(parents=True, exist_ok=True)
    save_json(cohort_info, summary_dir / "cohort_image_ids.json")
    return cohort_info


def _collect_repro_metadata(args: argparse.Namespace, chosen_model: str) -> Dict[str, Any]:
    """Thu thập phiên bản phần mềm, git commit và cấu hình AQSM chuẩn cho manifest."""
    import torch
    meta: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "model": chosen_model,
        "sampling_mode": getattr(args, "sampling_mode", "sequential"),
        "dataset_seed": getattr(args, "dataset_seed", 42),
        "pgd_steps": int(args.pgd_steps),
        "pgd_restarts": int(getattr(args, "pgd_restarts", 1)),
        "legacy_low_eps_steps": bool(getattr(args, "legacy_low_eps_steps", False)),
        "aqsm_canonical_params": {
            "lambda_suppr": 1.0,
            "lambda_rank": 1.2,
            "lambda_elev": 0.5,
            "bg_seed": 42,
            "batch_size_invariant": True,
        },
        "cli_args": vars(args),
    }
    for pkg in ("transformers", "pycocotools", "scipy", "numpy"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            meta[f"{pkg}_version"] = None
    try:
        git_out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(WORKSPACE_DIR),
        )
        meta["git_commit"] = git_out.stdout.strip() if git_out.returncode == 0 else None
    except Exception:
        meta["git_commit"] = None
    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Master Experiment Orchestrator: Chạy toàn bộ thực nghiệm Paper 1 (AQSM Mechanism)"
    )
    # 1. Tham số dữ liệu đầu vào & Mô hình
    parser.add_argument("--folder_image", type=str, default=str(COCO_VAL_DIR), help="Đường dẫn thư mục chứa ảnh COCO val2017 (5000 ảnh)")
    parser.add_argument("--annotations", type=str, default=str(COCO_ANN_FILE), help="Đường dẫn file instances_val2017.json")
    parser.add_argument("--model", type=str, default=str(MODEL_NAME), help="Kiến trúc hoặc checkpoint RT-DETR ('r18', 'r50', 'PekingU/rtdetr_r18vd', 'PekingU/rtdetr_r50vd')")
    parser.add_argument("--max_samples", type=int, default=COHORT_SIZE, help=f"Giới hạn số lượng ảnh chạy thực nghiệm (mặc định {COHORT_SIZE} ảnh đồng nhất, 5000 cho full COCO)")
    parser.add_argument("--num_images", type=int, default=None, help="Alias tương đương --max_samples (số lượng ảnh)")

    # 2. Tham số lưu trữ đầu ra
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục xuất kết quả thực nghiệm (summary JSON & raw CSV)")
    parser.add_argument("--cache_dir", type=str, default=str(ADV_CACHE_DIR), help="Thư mục lưu trữ bộ nhớ đệm mẫu đối kháng .npz")
    parser.add_argument("--fig_dir", type=str, default=str(FIG_DIR), help="Thư mục xuất hình ảnh biểu đồ vector PDF & PNG")

    # 3. Tham số phần cứng & thực thi
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị tính toán (cuda / cpu / auto)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size suy luận (tự động tối ưu theo VRAM nếu None)")
    parser.add_argument("--threads", type=int, default=8, help="Số luồng CPU tối đa cho PyTorch")

    # 4. Tham số lựa chọn task
    parser.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,8,10,11,7,9", help="Danh sách các tasks cần chạy (phân tách bởi dấu phẩy, mặc định: 0,1,2,3,4,5,6,8,10,11,7,9)")
    parser.add_argument("--latency_images", type=int, default=50, help="Số ảnh COCO đa dạng dùng cho profiling xen kẽ ở Task 6 (mặc định: 50)")
    parser.add_argument("--cnn_baseline", type=str, default="retinanet", choices=["none", "retinanet", "fasterrcnn"], help="Detector CNN+NMS đối chứng ở Task 6 (mặc định: retinanet)")
    parser.add_argument("--n_boot", type=int, default=1000, help="Số lần bootstrap CI trên pooled mAP ở Task 11 (mặc định: 1000)")
    parser.add_argument("--skip_cache_gen", action="store_true", default=False, help="Bỏ qua Task 0 (dùng On-The-Fly VRAM streaming 0 GB đĩa nếu chưa có cache)")
    parser.add_argument("--force_recompute", action="store_true", default=False, help="Bắt buộc sinh lại cache từ đầu kể cả khi đã có")
    parser.add_argument("--include_sweep", action="store_true", default=False, help="Tiền sinh thêm cache eps 1,2,4,8 ra đĩa (mặc định False để Task 5 chạy streaming 0 GB đĩa)")
    parser.add_argument("--sweep_epsilons", type=str, default="0.5,1,2,4,8,16", help="Danh sách epsilon /255 cho Task 5 (mặc định: '0.5,1,2,4,8,16')")
    parser.add_argument("--sweep_max_samples", type=int, default=None, help="Giới hạn cỡ mẫu riêng cho Task 5 Multi-Family Sweep (vd: 500)")
    parser.add_argument("--sweep_pgd_steps", type=int, default=None, help="Số bước lặp PGD riêng cho Task 5 Multi-Family Sweep (vd: 20)")
    parser.add_argument("--core_attacks_only", action="store_true", default=False, help="Chỉ quét 3 tấn công gốc trong Task 5 thay vì đủ 8 họ + nhiễu Gauss")
    parser.add_argument("--n_cal_disjoint", type=int, default=DISJOINT_CAL_SIZE, help=f"Cỡ tập ảnh sạch hiệu chuẩn không giao từ val2017 cho Task 8 (mặc định: {DISJOINT_CAL_SIZE})")
    parser.add_argument("--run_sqa_ablation", action="store_true", default=False, help="Chạy trực tiếp Live GPU Forward Pass cho SQA và các controls trong Task 8")
    default_seeds_str = ",".join(map(str, DEFAULT_MULTI_SEEDS))
    parser.add_argument("--run_multiseed", action="store_true", default=False, help="Bật Task 10 chạy thực nghiệm AQSM đa seed tự động khi truyền tập --tasks tùy chỉnh")
    parser.add_argument("--seeds", type=str, default=default_seeds_str, help=f"Danh sách random seeds cho Task 4 & Task 10 (mặc định: {default_seeds_str})")
    parser.add_argument("--pgd_steps", type=int, default=15, help="Số bước lặp PGD sinh mẫu đối kháng (mặc định 15)")
    parser.add_argument("--pgd_restarts", type=int, default=1, help="Số lần restart PGD mỗi ảnh (mặc định: 1)")
    parser.add_argument("--legacy_low_eps_steps", action="store_true", default=False, help="Giữ cắt bước <=10 cho eps<16 nếu cần tái lập cũ")
    parser.add_argument("--sampling_mode", type=str, default="sequential", choices=["sequential", "random"], help="Chiến lược chọn mẫu COCO ('sequential' hoặc 'random')")
    parser.add_argument("--dataset_seed", type=int, default=42, help="Seed chọn mẫu ngẫu nhiên khi --sampling_mode random (mặc định: 42)")
    parser.add_argument("--run_mem_penalty_sweep", action="store_true", default=False, help="Quét phạt memory lambda_mem in {5,20,50} trong Task 11")
    parser.add_argument("--run_pgd_convergence", action="store_true", default=False, help="Chạy kiểm định hội tụ PGD T in {15,30,50} và restarts in {1,3} ở Task 11")
    parser.add_argument("--convergence_samples", type=int, default=60, help="Số ảnh con kiểm định hội tụ PGD (mặc định: 60)")
    parser.add_argument("--skip_stats_audit", action="store_true", default=False, help="Bỏ qua bước hậu kiểm thống kê phi tham số cuối pipeline")
    parser.add_argument("--eps_255", type=float, default=None, help="Ngân sách nhiễu L_inf trên thang 255 (mặc định theo cấu hình)")
    parser.add_argument("--img_size", type=int, default=None, help="Kích thước ảnh vuông đầu vào (mặc định theo cấu hình)")
    args = parser.parse_args()

    if args.num_images is not None:
        args.max_samples = args.num_images

    chosen_model = resolve_model_name(args.model)
    os.environ["EDGE_SEC_MODEL"] = str(chosen_model)
    os.environ["EDGE_SEC_STEPS"] = str(args.pgd_steps)
    os.environ["EDGE_SEC_SAMPLING_MODE"] = str(args.sampling_mode)
    os.environ["EDGE_SEC_DATASET_SEED"] = str(args.dataset_seed)
    os.environ["EDGE_SEC_PGD_RESTARTS"] = str(args.pgd_restarts)
    os.environ["EDGE_SEC_LEGACY_LOW_EPS_STEPS"] = "1" if args.legacy_low_eps_steps else "0"
    eps_l_inf_arg = (float(args.eps_255) / 255.0) if args.eps_255 is not None else None
    if eps_l_inf_arg is not None:
        os.environ["EDGE_SEC_EPS"] = str(eps_l_inf_arg)
    if args.img_size is not None and int(args.img_size) > 0:
        os.environ["EDGE_SEC_IMG_SIZE"] = str(int(args.img_size))
    update_experiment_paths(
        folder_image=args.folder_image,
        annotations=args.annotations,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        fig_dir=args.fig_dir,
        model=chosen_model,
        pgd_steps=args.pgd_steps,
        eps_l_inf=eps_l_inf_arg,
        img_size=args.img_size,
        sampling_mode=args.sampling_mode,
        dataset_seed=args.dataset_seed,
        pgd_restarts=args.pgd_restarts,
        legacy_low_eps_steps=args.legacy_low_eps_steps,
    )

    t_global_start = time.time()
    hw_info = detect_hardware_environment(preferred_device=args.device)

    folder_p = Path(args.folder_image).resolve()
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_count = len([p for p in folder_p.iterdir() if p.suffix.lower() in valid_exts]) if folder_p.is_dir() else 0
    is_limited = args.max_samples is not None and int(args.max_samples) > 0
    effective_count = min(img_count, int(args.max_samples)) if is_limited else img_count

    print("=" * 85)
    print(" 🚀 HỆ THỐNG ĐIỀU PHỐI THỰC NGHIỆM TOÀN DIỆN (RT-DETR MECHANISM BREAKDOWN)")
    print("=" * 85)
    print(f" Kiến trúc Model      : {chosen_model}")
    print(f" Thư mục ảnh đầu vào  : {folder_p} (Tìm thấy {img_count} ảnh | Chạy: {effective_count} ảnh)")
    print(f" File Annotations COCO: {Path(args.annotations).resolve()}")
    if is_limited:
        print(f" Cấu hình Max Samples : {args.max_samples} ảnh")
    else:
        print(" Cấu hình Max Samples : Toàn bộ dataset")
    print(f" Thư mục đầu ra       : {Path(args.output_dir).resolve()}")
    print(f" Thư mục Cache        : {Path(args.cache_dir).resolve()}")
    print(f" Thư mục Figures      : {Path(args.fig_dir).resolve()}")
    print(f" Phần cứng nhận diện  : {hw_info['device_type'].upper()} ({hw_info.get('gpu_names', [hw_info.get('processor')])})")
    if hw_info["device_type"] == "cuda":
        print(f" Chi tiết GPU         : {hw_info['gpu_count']}x GPU | Tổng VRAM: {hw_info['total_vram_gb'][0]:.2f} GB | CUDA: {hw_info['cuda_version']}")
    else:
        print(f" Cấu hình CPU         : {hw_info['processor']} | Số luồng thiết lập: {args.threads}")
    print(f" Batch Size đề xuất   : {args.batch_size or hw_info['recommended_batch_size']}")
    print(f" Danh sách Tasks chạy : {args.tasks} | PGD Steps: {args.pgd_steps}")
    print("=" * 85)

    common_args = [
        "--folder_image", str(args.folder_image),
        "--annotations", str(args.annotations),
        "--output_dir", str(args.output_dir),
        "--cache_dir", str(args.cache_dir),
        "--threads", str(args.threads),
        "--device", str(args.device),
        "--model", str(chosen_model),
        "--max_samples", str(args.max_samples if args.max_samples is not None else 0),
        "--sampling_mode", str(args.sampling_mode),
        "--dataset_seed", str(args.dataset_seed),
    ]
    if args.batch_size is not None:
        common_args.extend(["--batch_size", str(args.batch_size)])

    base_dir = Path(__file__).resolve().parent
    summary_dir_path = Path(args.output_dir) / "summary_json"
    cohort_manifest = _save_cohort_manifest(
        folder_image=folder_p,
        max_samples=args.max_samples,
        sampling_mode=args.sampling_mode,
        dataset_seed=args.dataset_seed,
        summary_dir=summary_dir_path,
    )
    if args.skip_cache_gen:
        print(f">>> [Zero-Disk Mode] --skip_cache_gen bật: bỏ qua Task 0, các task dùng On-The-Fly VRAM streaming khi thiếu cache (Cohort={cohort_manifest['n_selected']} ảnh, sampling={args.sampling_mode}).")

    registry = _build_task_registry(base_dir, args, common_args)

    tasks_to_run = [int(t.strip()) for t in args.tasks.split(",") if t.strip().isdigit()]
    if getattr(args, "run_multiseed", False) and 10 not in tasks_to_run:
        if 9 in tasks_to_run:
            tasks_to_run.insert(tasks_to_run.index(9), 10)
        else:
            tasks_to_run.append(10)
    task_durations: Dict[str, float] = {}
    task_statuses: Dict[str, str] = {}

    for task_id in tasks_to_run:
        if task_id not in registry:
            print(f"[CẢNH BÁO] Bỏ qua Task không hợp lệ: {task_id}")
            continue

        task_spec = registry[task_id]
        if "skip_condition" in task_spec and task_spec["skip_condition"]():
            print(f">>> Bỏ qua {task_spec['name']} theo cấu hình yêu cầu.")
            continue

        task_args = task_spec["args_builder"]()
        try:
            dur = run_subtask(
                script_path=task_spec["script"],
                args_list=task_args,
                task_name=task_spec["title"],
                log_file=task_spec["log_file"],
            )
            task_durations[task_spec["name"]] = dur
            task_statuses[task_spec["name"]] = "PASS"
        except Exception as e:
            task_statuses[task_spec["name"]] = "FAIL"
            print(f"\n[LỖI NGHIÊM TRỌNG] {task_spec['name']} thất bại: {e}")
            raise

    # Tự động hậu kiểm thống kê phi tham số & Holm-Bonferroni nếu đầy đủ CSV thô
    stats_script = base_dir / "tools" / "compute_nonparametric_statistics.py"
    raw_dir_chk = Path(args.output_dir) / "raw_csv"
    causal_csv_chk = raw_dir_chk / "causal_anova_per_image_aqsm.csv"
    tel_csv_chk = (raw_dir_chk / "attention_telemetry_per_image.csv").exists() or (raw_dir_chk / "deformable_attention_telemetry.csv").exists()
    if not getattr(args, "skip_stats_audit", False) and stats_script.exists() and causal_csv_chk.exists() and tel_csv_chk:
        try:
            dur_stats = run_subtask(
                script_path=stats_script,
                args_list=["--output_dir", str(args.output_dir)],
                task_name="Post-Run Statistical Audit & Holm-Bonferroni",
                log_file=Path(args.output_dir) / "logs" / "stats_audit.log",
            )
            task_durations["Statistical Audit"] = dur_stats
            task_statuses["Statistical Audit"] = "PASS"
        except Exception as e_st:
            task_statuses["Statistical Audit"] = f"WARN: {e_st}"
            print(f"[CẢNH BÁO] Hậu kiểm thống kê không thể hoàn tất: {e_st}")

    total_elapsed = time.time() - t_global_start
    repro_meta = _collect_repro_metadata(args, chosen_model=chosen_model)

    # Xuất manifest tổng kết
    manifest_data = {
        "status": "SUCCESS",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_sec": round(total_elapsed, 2),
        "total_runtime_formatted": format_duration(total_elapsed),
        "dataset": {
            "image_folder": str(folder_p),
            "total_images": img_count,
            "evaluated_images": effective_count,
            "annotations_file": str(Path(args.annotations).resolve()),
            "sampling_mode": args.sampling_mode,
            "dataset_seed": args.dataset_seed,
            "cohort_sha256": cohort_manifest.get("cohort_sha256"),
        },
        "reproducibility_metadata": repro_meta,
        "hardware_environment": hw_info,
        "task_execution_times_sec": task_durations,
        "task_statuses": task_statuses,
        "output_artifacts": {
            "summary_json_directory": str(Path(args.output_dir) / "summary_json"),
            "raw_csv_directory": str(Path(args.output_dir) / "raw_csv"),
            "figures_directory": str(Path(args.fig_dir).resolve()),
            "logs_directory": str(Path(args.output_dir) / "logs"),
            "table_mappings": {
                "Table 1 & Table 2 & Table 9": "matched_budget_sweep.json / query_selection_dynamics.json",
                "Table 3 & Table 4": "causal_swap_results_aqsm.json / vanishing / taskpgd",
                "Table 5": "encoder_memory_analysis.json",
                "Table 6": "query_selection_dynamics.json",
                "Table 7": "deformable_attention_telemetry.json",
                "Table 8": "controlled_misrouting_results.json",
                "Table 10": "edge_latency_results.json",
                "Table 11": "defense_esm_evaluation.json",
                "Table 12": "hardening_evaluation_results.json",
                "Table 13": "multimodel_and_seed_stability_summary.json",
                "Task 11 Ablation & Baselines": "tripartite_ablation_results.json / ablation_and_baselines_summary.json",
            },
        },
    }

    manifest_path = Path(args.output_dir) / "final_experiment_manifest.json"
    save_json(manifest_data, manifest_path)

    print("\n" + "=" * 85)
    print(" 🎉 TOÀN BỘ CHUỖI THỰC NGHIỆM ĐÃ HOÀN TẤT THÀNH CÔNG VẺ VANG!")
    print("=" * 85)
    print(f" Tổng thời gian thực thi : {format_duration(total_elapsed)} ({total_elapsed:.2f}s)")
    print(f" Thư mục kết quả tổng hợp: {Path(args.output_dir) / 'summary_json'}")
    print(f" Thư mục số liệu thô CSV : {Path(args.output_dir) / 'raw_csv'}")
    print(f" Thư mục biểu đồ bài báo : {Path(args.fig_dir).resolve()}")
    print(f" File Manifest nghiệm thu: {manifest_path}")
    print("=" * 85)
    print(f"{'Tên Task':<35s} | {'Trạng thái':<10s} | {'Thời gian':<15s}")
    print("-" * 65)
    for task_name, dur in task_durations.items():
        status = task_statuses.get(task_name, "DONE")
        print(f"{task_name:<35s} | {status:<10s} | {format_duration(dur):>10s} ({dur:6.2f}s)")
    print("=" * 85)


if __name__ == "__main__":
    main()
