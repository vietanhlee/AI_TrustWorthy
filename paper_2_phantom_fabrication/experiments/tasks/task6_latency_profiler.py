# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task6_latency_profiler
Mục đích: CLI Task 6 (chuẩn Paper 1 Task 6) - Đo đạc chuyên sâu hiệu năng & độ trễ biên:
  1. Stage-Wise RT-DETR Latency Profiling (Clean vs EQF vs DQF) trên phần cứng thực tế.
  2. Kiểm định Tương Đương Ghép Cặp (Paired TOST Equivalence Test, biên ±1.0 ms và ±5% baseline)
     chứng minh định lượng tính bất biến độ trễ (Computational Latency Invariance) trên RT-DETR.
  3. Đo Isolated Post-Processing Filter Latency cho toàn bộ 8 bộ lọc phòng thủ (Raw, Std NMS,
     DIoU-NMS, Soft-NMS, Containment-NMS, Threshold, DBSCAN, SQD-Filter) trên cả Clean và EQF.
  4. Xuất chuẩn Paper 1:
       - outputs/stage6_latency_telemetry.json
       - outputs/summary_json/table6_latency_profile.json
       - outputs/raw_csv/latency_profiler_raw.csv
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import RTDetrForObjectDetection

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial
from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    load_flexible_coco_cohort,
    postprocess_rtdetr_predictions,
)
from paper_2_phantom_fabrication.defenses.baseline_defenses import profile_isolated_filter_latency
from paper_2_phantom_fabrication.experiments.config import (
    OPERATIONAL_SCORE_THRESHOLD,
    get_img_size,
    get_model_tag,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
    resolve_pgd_schedule,
    update_experiment_paths,
)
from paper_2_phantom_fabrication.utils.cli import create_base_parser, resolve_effective_num_images
from paper_2_phantom_fabrication.utils.device import clear_gpu_memory, detect_hardware, setup_cpu_threads
from paper_2_phantom_fabrication.utils.io_helpers import save_dicts_to_csv, save_json
from paper_2_phantom_fabrication.utils.stats import compute_paired_tost_equivalence


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_single_forward_ms(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> float:
    _sync_device(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(pixel_values=x)
    _sync_device(device)
    return float((time.perf_counter() - t0) * 1000.0)


def run_latency_profiler(
    image_folder: str,
    annotations_path: str | None,
    output_dir: str,
    model_name: str,
    n_samples: int = 50,
    seed: int = 42,
    device_str: str = "auto",
    pgd_steps: int = 8,
    target_class: int = 1,
    random_start: bool = False,
    filter_timing_repeats: int = 10,
) -> Dict[str, Any]:
    """Đo lường Paired Timing Invariance (TOST) và Isolated Post-Processing Filter Latency."""
    resolved_model = resolve_model_name(model_name)
    m_tag = get_model_tag(resolved_model)
    out_dir = Path(output_dir).resolve()
    update_experiment_paths(output_dir=out_dir, model=resolved_model)

    hw_info = detect_hardware(device_str)
    device = torch.device(hw_info["primary_device"])
    img_size = int(get_img_size())

    ann_file = discover_coco_annotations(Path(image_folder), annotations_path)
    cohort = load_flexible_coco_cohort(
        image_folder=image_folder,
        annotations_path=ann_file,
        n_samples=n_samples,
        seed=seed,
        img_size=img_size,
        preload_images=False,
    )
    dataset = cohort["dataset"]
    n_eval = len(dataset)
    if n_eval < 2:
        raise RuntimeError(f"Cần ít nhất 2 ảnh cho Latency Profiler (hiện có N={n_eval}).")

    model = load_detr_family_model(resolved_model, device=device)
    eff_steps, alpha = resolve_pgd_schedule(16.0 / 255.0, base_steps=pgd_steps)

    # Warmup phần cứng (5 lượt)
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(5):
        _measure_single_forward_ms(model, dummy, device)

    clean_ms_list: List[float] = []
    eqf_ms_list: List[float] = []
    dqf_ms_list: List[float] = []
    raw_rows: List[Dict[str, Any]] = []

    decoded_clean: List[Dict[str, Any]] = []
    decoded_eqf: List[Dict[str, Any]] = []

    for idx in range(n_eval):
        img_t, cohort_idx = dataset[idx]
        image_id = int(cohort["image_ids"][int(cohort_idx)])
        x_clean = img_t.unsqueeze(0).to(device)

        x_eqf = generate_batch_adversarial(
            model=model, bx=x_clean, attack_type="EQF", target_class_idx=target_class,
            epsilon=16.0 / 255.0, alpha=alpha, steps=eff_steps,
            random_start=random_start, pgd_seed=seed + idx if random_start else None,
        )
        x_dqf = generate_batch_adversarial(
            model=model, bx=x_clean, attack_type="DQF", target_class_idx=target_class,
            epsilon=16.0 / 255.0, alpha=alpha, steps=eff_steps,
            random_start=random_start, pgd_seed=seed + 1000 + idx if random_start else None,
        )

        # Đo ghép cặp theo thứ tự luân phiên để khử drift nhiệt độ GPU/CPU
        t_clean = _measure_single_forward_ms(model, x_clean, device)
        t_eqf = _measure_single_forward_ms(model, x_eqf, device)
        t_dqf = _measure_single_forward_ms(model, x_dqf, device)

        clean_ms_list.append(t_clean)
        eqf_ms_list.append(t_eqf)
        dqf_ms_list.append(t_dqf)

        with torch.no_grad():
            out_c = model(pixel_values=x_clean)
            out_e = model(pixel_values=x_eqf)
        decoded_clean.extend(
            postprocess_rtdetr_predictions(
                out_c.logits.detach().cpu(), out_c.pred_boxes.detach().cpu(),
                score_thresh=OPERATIONAL_SCORE_THRESHOLD, mode="per_query_max",
            )
        )
        decoded_eqf.extend(
            postprocess_rtdetr_predictions(
                out_e.logits.detach().cpu(), out_e.pred_boxes.detach().cpu(),
                score_thresh=OPERATIONAL_SCORE_THRESHOLD, mode="per_query_max",
            )
        )

        raw_rows.append({
            "image_id": image_id,
            "model_tag": m_tag,
            "device": device.type,
            "clean_forward_ms": round(t_clean, 4),
            "eqf_forward_ms": round(t_eqf, 4),
            "dqf_forward_ms": round(t_dqf, 4),
            "delta_eqf_ms": round(t_eqf - t_clean, 4),
            "delta_dqf_ms": round(t_dqf - t_clean, 4),
            "clean_boxes": len(decoded_clean[-1]["boxes"]),
            "eqf_boxes": len(decoded_eqf[-1]["boxes"]),
        })

    clean_arr = np.asarray(clean_ms_list, dtype=np.float64)
    eqf_arr = np.asarray(eqf_ms_list, dtype=np.float64)
    dqf_arr = np.asarray(dqf_ms_list, dtype=np.float64)

    rel_bound_5pct = max(0.05 * float(np.mean(clean_arr)), 0.1)
    tost_eqf_1ms = compute_paired_tost_equivalence(eqf_arr, clean_arr, bound=1.0, alpha=0.05, metric_unit="ms")
    tost_dqf_1ms = compute_paired_tost_equivalence(dqf_arr, clean_arr, bound=1.0, alpha=0.05, metric_unit="ms")
    tost_eqf_5pct = compute_paired_tost_equivalence(eqf_arr, clean_arr, bound=rel_bound_5pct, alpha=0.05, metric_unit="ms")
    tost_dqf_5pct = compute_paired_tost_equivalence(dqf_arr, clean_arr, bound=rel_bound_5pct, alpha=0.05, metric_unit="ms")

    # Đo Isolated Filter Latency trên CPU cho toàn bộ 8 bộ lọc hậu xử lý
    def_configs = [
        {"name": "No Defense (Raw Model)", "type": "raw", "kwargs": {}},
        {"name": "Standard NMS (IoU=0.50)", "type": "nms", "kwargs": {"iou_thresh": 0.50}},
        {"name": "DIoU-NMS (IoU=0.50)", "type": "diou", "kwargs": {"iou_thresh": 0.50}},
        {"name": "Soft-NMS (sigma=0.50)", "type": "soft_nms", "kwargs": {"sigma": 0.50}},
        {"name": "Containment-NMS (IoMin=0.50)", "type": "containment", "kwargs": {"iomin_thresh": 0.50}},
        {"name": "Threshold Elevation (tau=0.50)", "type": "thresh", "kwargs": {"thresh": 0.50}},
        {"name": "Spatial DBSCAN (eps=0.15)", "type": "dbscan", "kwargs": {"eps": 0.15}},
        {"name": "SQD-Filter (dist=0.15)", "type": "sqd", "kwargs": {"dist_thresh": 0.15}},
    ]

    isolated_filters: List[Dict[str, Any]] = []
    for cfg in def_configs:
        lat_clean = profile_isolated_filter_latency(
            decoded_clean, defense_type=cfg["type"], score_th=OPERATIONAL_SCORE_THRESHOLD,
            kwargs=cfg["kwargs"], num_warmup=2, num_repeats=filter_timing_repeats,
        )
        lat_eqf = profile_isolated_filter_latency(
            decoded_eqf, defense_type=cfg["type"], score_th=OPERATIONAL_SCORE_THRESHOLD,
            kwargs=cfg["kwargs"], num_warmup=2, num_repeats=filter_timing_repeats,
        )
        isolated_filters.append({
            "name": cfg["name"],
            "type": cfg["type"],
            "clean_isolated_ms": lat_clean,
            "eqf_isolated_ms": lat_eqf,
            "avg_boxes_clean": float(np.mean([len(d["boxes"]) for d in decoded_clean])),
            "avg_boxes_eqf": float(np.mean([len(d["boxes"]) for d in decoded_eqf])),
        })

    def _stats_summary(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95.0)),
            "fps": float(1000.0 / max(float(np.mean(arr)), 1e-6)),
        }

    result = {
        "model_name": resolved_model,
        "model_tag": m_tag,
        "device": device.type,
        "hardware": hw_info,
        "n_samples": n_eval,
        "rtdetr_forward_latency": {
            "Clean": _stats_summary(clean_arr),
            "EQF": _stats_summary(eqf_arr),
            "DQF": _stats_summary(dqf_arr),
        },
        "paired_tost_timing_invariance": {
            "EQF_vs_Clean_bound_1ms": tost_eqf_1ms,
            "DQF_vs_Clean_bound_1ms": tost_dqf_1ms,
            "EQF_vs_Clean_bound_5pct": tost_eqf_5pct,
            "DQF_vs_Clean_bound_5pct": tost_dqf_5pct,
        },
        "isolated_postproc_filter_latency": isolated_filters,
    }

    csv_path = get_raw_csv_dir() / "latency_profiler_raw.csv"
    save_dicts_to_csv(raw_rows, csv_path)
    out_json = out_dir / "stage6_latency_telemetry.json"
    summary_json = get_summary_json_dir() / "table6_latency_profile.json"
    save_json(result, out_json)
    save_json(result, summary_json)

    del model
    clear_gpu_memory()
    return result


def main() -> None:
    parser = create_base_parser("Edge Latency Profiler & Paired TOST Invariance (Table 6)", task_name="Task 6")
    parser.add_argument("--timing_repeats", type=int, default=10, help="Số lần lặp đo Isolated Filter Latency")
    args = parser.parse_args()

    setup_cpu_threads(args.threads)
    eff_n = resolve_effective_num_images(args, fallback=50)
    resolved_model = resolve_model_name(args.model)

    print("=" * 80)
    print(" [TASK 6] EDGE LATENCY PROFILER & PAIRED TOST TIMING INVARIANCE")
    print(f" Mô hình     : {resolved_model} | N={eff_n} | Repeats={args.timing_repeats}")
    print("=" * 80)

    res = run_latency_profiler(
        image_folder=args.folder_image,
        annotations_path=args.annotations,
        output_dir=args.output_dir,
        model_name=resolved_model,
        n_samples=eff_n,
        seed=args.dataset_seed,
        device_str=args.device,
        pgd_steps=args.pgd_steps,
        target_class=args.target_class,
        random_start=args.random_start,
        filter_timing_repeats=args.timing_repeats,
    )
    tost_eqf = res["paired_tost_timing_invariance"]["EQF_vs_Clean_bound_5pct"]
    print(
        f"\n[HOÀN TẤT TASK 6] Clean={res['rtdetr_forward_latency']['Clean']['mean_ms']:.2f}ms | "
        f"EQF={res['rtdetr_forward_latency']['EQF']['mean_ms']:.2f}ms | "
        f"TOST(±5%) equivalent={tost_eqf.get('is_equivalent')} (p={tost_eqf.get('p_tost')})"
    )


if __name__ == "__main__":
    main()
