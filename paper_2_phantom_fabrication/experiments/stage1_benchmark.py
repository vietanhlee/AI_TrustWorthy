# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.stage1_benchmark
Mục đích: Thực thi Task 1 - Đánh giá đa hạt giống (Multi-Seed Benchmark) chuẩn Paper 1:
  - Hỗ trợ đa kiến trúc RT-DETR (--model r18 / r50 / ...), không hardcode rtdetr_r18vd.
  - So sánh công bằng (Matched-Protocol: cùng eps, cùng T, cùng K_bg=50) giữa RT-DETR và YOLOv8
    (cả chế độ localized lẫn dispersed TOG-style) và tùy chọn YOLOv10 (NMS-free CNN).
  - Áp dụng thống kê 2 tầng chuẩn Paper 1 (Two-Tier Statistics):
      * Tier 1: Across-Seed Stability (Mean, Sample SD ddof=1, Min, Max, Range, CV%, SNR_seed).
      * Tier 2: Within-Seed Per-Image Wilcoxon + Rank-Biserial r_rb + Bootstrap 95% CI + Holm-Bonferroni.
  - Xuất tự động `outputs/raw_csv/stage1_multiseed_per_image.csv` và `outputs/summary_json/table1_multiseed_benchmark.json`.
"""

import gc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats
import torch
from transformers import AutoModelForObjectDetection, RTDetrForObjectDetection

from paper_2_phantom_fabrication.core.coco_gt import (
    evaluate_coco_predictions,
    load_flexible_coco_cohort,
)
from paper_2_phantom_fabrication.core.hardware import benchmark_model_latency, benchmark_yolo_latency
from paper_2_phantom_fabrication.defenses.baseline_defenses import evaluate_defenses_suite
from paper_2_phantom_fabrication.experiments.config import (
    EQF_FAKE_QUERIES,
    PGD_NUM_STEPS,
    YOLO_MATCHED_FAKE_ANCHORS,
    get_dataset_seed,
    get_img_size,
    get_model_name,
    get_model_tag,
    get_raw_csv_dir,
    get_sampling_mode,
    get_summary_json_dir,
    resolve_model_name,
)
from paper_2_phantom_fabrication.experiments.streaming_evaluator import (
    get_cohort_dataloader,
    run_streaming_condition_eval,
)
from paper_2_phantom_fabrication.utils.io_helpers import (
    compute_sha256_file,
    save_dicts_to_csv,
    save_json,
)
from paper_2_phantom_fabrication.utils.stats import (
    evaluate_multiseed_statistical_evidence,
    holm_bonferroni_adjust,
)

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

logger = logging.getLogger("Stage1Benchmark")
EXPERIMENTS_DIR = Path(__file__).resolve().parent
PAPER2_DIR = EXPERIMENTS_DIR.parent
PROJECT_ROOT = PAPER2_DIR.parent


def _paired_t_summary(differences: np.ndarray) -> Dict[str, Any]:
    """Kiểm định t ghép cặp hai phía trên chênh lệch giữa các seed (ddof=1)."""
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or differences.size < 2 or not np.isfinite(differences).all():
        return {"t_statistic": None, "p_value": None, "df": max(0, int(differences.size) - 1), "test_type": "insufficient_seeds"}
    mean = float(differences.mean())
    std = float(differences.std(ddof=1))
    df = int(differences.size - 1)
    if std == 0.0:
        if mean == 0.0:
            return {"t_statistic": 0.0, "p_value": 1.0, "df": df, "test_type": "paired_t_constant_zero_difference"}
        return {"t_statistic": None, "p_value": None, "df": df, "test_type": "paired_t_undefined_zero_variance"}
    t_value = mean / (std / np.sqrt(differences.size))
    return {
        "t_statistic": float(t_value),
        "p_value": float(stats.t.sf(abs(t_value), df=df) * 2.0),
        "df": df,
        "test_type": "paired_two_tailed_student_t",
    }


def _sample_std(vals: List[float]) -> float:
    """Độ lệch chuẩn mẫu chuẩn học thuật (ddof=1 khi n > 1, 0.0 khi n <= 1)."""
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def _discover_yolo_checkpoint(custom_path: str = "", default_names: Sequence[str] = ("yolov8s.pt", "yolov8n.pt")) -> Optional[Path]:
    """Tìm tệp trọng số YOLO cục bộ (ưu tiên đường dẫn chỉ định)."""
    if custom_path and Path(custom_path).is_file():
        return Path(custom_path).resolve()
    search_dirs = [PROJECT_ROOT, PAPER2_DIR, Path.cwd()]
    for name in default_names:
        for d in search_dirs:
            cand = d / name
            if cand.is_file():
                return cand.resolve()
    return None


def run_stage_1_benchmark(
    image_folder: Path,
    annotations_path: Optional[Path],
    seeds: List[int],
    n_samples_per_seed: int,
    device: torch.device,
    hw_info: Dict[str, Any],
    batch_size: int,
    cache_dir: Optional[str] = None,
    skip_cache_gen: bool = False,
    force_recompute: bool = False,
    model_name: Optional[str] = None,
    yolo_model_path: str = "",
    yolo_nms_free_path: str = "",
    pgd_steps: int = PGD_NUM_STEPS,
    target_class_idx: int = 1,
    k_fake_eqf: int = EQF_FAKE_QUERIES,
    k_fake_yolo: int = YOLO_MATCHED_FAKE_ANCHORS,
    random_start: bool = False,
    pgd_restarts: int = 1,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Thực thi Task 1: Multi-Seed Benchmark & Matched-Protocol Architecture Comparison (Table 1 & Table 4).
    """
    if len(seeds) < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("Benchmark requires at least one unique seed (recommended >= 3 seeds)")

    resolved_model = resolve_model_name(model_name or get_model_name())
    m_tag = get_model_tag(resolved_model)
    img_size = int(get_img_size())

    logger.info("=" * 80)
    logger.info(
        f"KHỞI ĐỘNG TASK 1: MULTI-SEED BENCHMARK | Model={resolved_model} | "
        f"Seeds={seeds} | N={n_samples_per_seed}/seed | K_eqf={k_fake_eqf}, K_yolo={k_fake_yolo}"
    )
    logger.info("=" * 80)

    try:
        raw_model = AutoModelForObjectDetection.from_pretrained(resolved_model).eval().to(device)
    except Exception:
        raw_model = RTDetrForObjectDetection.from_pretrained(resolved_model).eval().to(device)

    dummy_sample = torch.randn(1, 3, img_size, img_size, device=device)
    rtdetr_latency = benchmark_model_latency(raw_model, dummy_sample, device, img_size=img_size)
    logger.info(f"Độ trễ RT-DETR ({m_tag}) trên {device.type.upper()}: {rtdetr_latency['mean_ms']:.2f} ± {rtdetr_latency['std_ms']:.2f} ms")

    if hw_info.get("num_gpus", 0) > 1 and device.type == "cuda":
        model = torch.nn.DataParallel(raw_model)
    else:
        model = raw_model

    if not HAS_YOLO:
        raise RuntimeError("Ultralytics is required for YOLO baseline benchmarking; no static fallback permitted.")

    yolo_ckpt = _discover_yolo_checkpoint(yolo_model_path, ("yolov8s.pt", "yolov8n.pt"))
    chosen_yolo = str(yolo_ckpt) if yolo_ckpt is not None else (yolo_model_path or "yolov8s.pt")
    yolo_model = YOLO(chosen_yolo)
    if hasattr(yolo_model, "to"):
        yolo_model.to(device)
    yolo_latency = benchmark_yolo_latency(yolo_model, device)
    actual_yolo_path = Path(getattr(yolo_model, "ckpt_path", chosen_yolo)).resolve()
    logger.info(f"Đã nạp YOLOv8 baseline: {actual_yolo_path} ({yolo_latency['mean_ms']:.2f} ± {yolo_latency['std_ms']:.2f} ms)")

    # Tùy chọn YOLOv10 (NMS-free CNN) để tách bạch yếu tố NMS-free vs Transformer
    yolo_nms_free_model = None
    yolo10_latency = None
    yolo10_ckpt = _discover_yolo_checkpoint(yolo_nms_free_path, ("yolov10s.pt", "yolov10n.pt"))
    chosen_y10 = str(yolo10_ckpt) if yolo10_ckpt is not None else (yolo_nms_free_path.strip() if yolo_nms_free_path else "")
    if chosen_y10:
        try:
            yolo_nms_free_model = YOLO(chosen_y10)
            if hasattr(yolo_nms_free_model, "to"):
                yolo_nms_free_model.to(device)
            yolo10_latency = benchmark_yolo_latency(yolo_nms_free_model, device)
            logger.info(f"Đã nạp YOLOv10 (NMS-free CNN): {chosen_y10} ({yolo10_latency['mean_ms']:.2f} ms)")
        except Exception as e:
            logger.warning(f"Không thể nạp YOLOv10 ({chosen_y10}): {e}")
            yolo_nms_free_model = None

    conditions = ["Clean", "Gaussian_Noise", "Untargeted_PGD", "TOG_Fabrication", "Daedalus_Flood", "EQF", "DQF"]
    all_seed_results: List[Dict[str, Any]] = []
    per_image_csv_rows: List[Dict[str, Any]] = []

    # Lưu per-image vectors theo từng seed phục vụ Two-Tier Nonparametric Statistics
    eqf_displ_by_seed: Dict[int, List[float]] = {}
    untarg_displ_by_seed: Dict[int, List[float]] = {}
    eqf_pht_by_seed: Dict[int, List[float]] = {}
    clean_pht_by_seed: Dict[int, List[float]] = {}
    yolo_pht_by_seed: Dict[int, List[float]] = {}

    for seed_idx, seed in enumerate(seeds, 1):
        cohort_seed = get_dataset_seed() if get_sampling_mode() == "sequential" else seed
        logger.info(
            f"\n--- [Seed {seed_idx}/{len(seeds)}] (PGD Seed={seed}, Cohort Seed={cohort_seed}, "
            f"Mode={get_sampling_mode()}, N={n_samples_per_seed}) ---"
        )
        cohort = load_flexible_coco_cohort(
            image_folder, annotations_path, n_samples=n_samples_per_seed, seed=cohort_seed, img_size=img_size, preload_images=False
        )
        gt_list = cohort["gt_list"]
        dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)

        seed_rtdetr_metrics: Dict[str, Any] = {}

        # 1. Clean
        res_clean = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="Clean", gt_list=gt_list,
            target_class_idx=target_class_idx, device=device, save_logits_and_boxes=True,
            yolo_model=yolo_model, desc=f"Seed {seed} [Clean]", image_ids=cohort["image_ids"],
            model_tag=m_tag,
        )
        clean_topk = res_clean["clean_topk"]
        clean_logits, clean_boxes = res_clean["logits"], res_clean["pred_boxes"]
        clean_pht_by_seed[seed] = [float(x) for x in res_clean["phantoms_per_image"]]

        # 2. Gaussian Noise
        res_noise = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="Gaussian_Noise", gt_list=gt_list,
            target_class_idx=target_class_idx, device=device, clean_topk_reference=clean_topk,
            desc=f"Seed {seed} [Noise]", image_ids=cohort["image_ids"], pgd_seed=seed, model_tag=m_tag,
        )

        # 3. Untargeted PGD
        res_pgd = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="Untargeted_PGD", gt_list=gt_list,
            target_class_idx=target_class_idx, steps=pgd_steps, device=device,
            clean_topk_reference=clean_topk, desc=f"Seed {seed} [PGD]",
            image_ids=cohort["image_ids"], cache_dir=cache_dir, skip_cache_gen=skip_cache_gen,
            force_recompute=force_recompute, model_tag=m_tag, random_start=random_start,
            pgd_seed=seed if random_start else None, pgd_restarts=pgd_restarts,
        )
        untarg_displ_by_seed[seed] = list(res_pgd["displacement_rates_raw"])

        # 3b. Related-Work Baselines: TOG-Fabrication (Chow et al.) & Daedalus-Flood (Wang et al.)
        res_tog = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="TOG_Fabrication", gt_list=gt_list,
            target_class_idx=target_class_idx, steps=pgd_steps, device=device,
            clean_topk_reference=clean_topk, desc=f"Seed {seed} [TOG-Fab]",
            image_ids=cohort["image_ids"], cache_dir=cache_dir, skip_cache_gen=skip_cache_gen,
            force_recompute=force_recompute, model_tag=m_tag, k_fake_eqf=k_fake_eqf,
            random_start=random_start, pgd_seed=seed if random_start else None, pgd_restarts=pgd_restarts,
        )
        res_daed = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="Daedalus_Flood", gt_list=gt_list,
            target_class_idx=target_class_idx, steps=pgd_steps, device=device,
            clean_topk_reference=clean_topk, desc=f"Seed {seed} [Daedalus]",
            image_ids=cohort["image_ids"], cache_dir=cache_dir, skip_cache_gen=skip_cache_gen,
            force_recompute=force_recompute, model_tag=m_tag, k_fake_eqf=k_fake_eqf,
            random_start=random_start, pgd_seed=seed if random_start else None, pgd_restarts=pgd_restarts,
        )

        # 4. EQF (+ Matched-Protocol YOLOv8 localized)
        res_eqf = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="EQF", gt_list=gt_list,
            target_class_idx=target_class_idx, steps=pgd_steps, device=device,
            clean_topk_reference=clean_topk, save_logits_and_boxes=True,
            yolo_model=yolo_model, yolo_attack_mode="localized", k_fake_yolo=k_fake_yolo,
            desc=f"Seed {seed} [EQF]", image_ids=cohort["image_ids"], cache_dir=cache_dir,
            skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
            model_tag=m_tag, k_fake_eqf=k_fake_eqf, random_start=random_start,
            pgd_seed=seed if random_start else None, pgd_restarts=pgd_restarts,
            compute_geometry=(seed_idx == 1),
        )
        eqf_logits, eqf_boxes = res_eqf["logits"], res_eqf["pred_boxes"]
        eqf_displ_by_seed[seed] = list(res_eqf["displacement_rates_raw"])
        eqf_pht_by_seed[seed] = [float(x) for x in res_eqf["phantoms_per_image"]]
        yolo_pht_by_seed[seed] = [float(m["phantoms"]) for m in res_eqf["yolo_matched"]]

        # 5. DQF
        res_dqf = run_streaming_condition_eval(
            model=model, dataloader=dataloader, condition="DQF", gt_list=gt_list,
            target_class_idx=target_class_idx, steps=pgd_steps, device=device,
            clean_topk_reference=clean_topk, save_logits_and_boxes=True,
            desc=f"Seed {seed} [DQF]", image_ids=cohort["image_ids"], cache_dir=cache_dir,
            skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
            model_tag=m_tag, random_start=random_start,
            pgd_seed=seed if random_start else None, pgd_restarts=pgd_restarts,
        )
        dqf_logits, dqf_boxes = res_dqf["logits"], res_dqf["pred_boxes"]

        # Ghi nhận bản ghi per-image ra CSV phục vụ kiểm toán thống kê phi tham số
        for cond_name, cond_res in [
            ("Clean", res_clean),
            ("Gaussian_Noise", res_noise),
            ("Untargeted_PGD", res_pgd),
            ("TOG_Fabrication", res_tog),
            ("Daedalus_Flood", res_daed),
            ("EQF", res_eqf),
            ("DQF", res_dqf),
        ]:
            seed_rtdetr_metrics[cond_name] = {
                "mAP50_benchmark": cond_res["mAP50_benchmark"],
                "mAP50_operational": cond_res["mAP50_operational"],
                "mAP50_95": cond_res["metrics"]["mAP@50:95"],
                "active_mean": cond_res["active_mean"],
                "phantoms_mean": cond_res["phantoms_mean"],
                "precision_mean": cond_res["precision_mean"],
                "recall_mean": cond_res["recall_mean"],
                "asr_fab_pct": cond_res["asr_fab_pct"],
                "asr_3_pct": cond_res["asr_3_pct"],
                "asr_5_pct": cond_res["asr_5_pct"],
                "asr_10_pct": cond_res["asr_10_pct"],
                "stratified_gt_presence": cond_res["stratified_gt_presence"],
                "displacement_rate_mean": cond_res["displacement_rate_mean"],
                "displacement_rates_raw": cond_res["displacement_rates_raw"],
            }
            if cond_name == "EQF":
                seed_rtdetr_metrics[cond_name]["pyramid_distribution"] = cond_res["pyramid_phantom_distribution"]
                if "geometry_telemetry" in cond_res:
                    seed_rtdetr_metrics[cond_name]["geometry_summary"] = cond_res["geometry_telemetry"]["summary"]
                    seed_rtdetr_metrics[cond_name]["encoder_level_to_decoder_area"] = cond_res["geometry_telemetry"]["encoder_level_to_decoder_area"]

            for m_row in cond_res["matched_stats"]:
                per_image_csv_rows.append({
                    "seed": seed,
                    "model": m_tag,
                    "condition": cond_name,
                    "image_id": m_row.get("image_id"),
                    "active": m_row.get("active", 0),
                    "tp": m_row.get("tp", 0),
                    "fp": m_row.get("fp", 0),
                    "fp_target": m_row.get("fp_target", 0),
                    "fp_other": m_row.get("fp_other", 0),
                    "phantoms": m_row.get("phantoms", 0),
                    "precision": round(float(m_row.get("precision", 0.0)), 4),
                    "recall": round(float(m_row.get("recall", 0.0)), 4),
                    "is_asr_1": m_row.get("is_asr_1", 0),
                    "is_asr_3": m_row.get("is_asr_3", 0),
                    "is_asr_5": m_row.get("is_asr_5", 0),
                    "displacement_rate": m_row.get("displacement_rate", 0.0),
                })

        # 6. Tổng hợp YOLOv8 (Localized + Dispersed TOG-style Matched-Protocol)
        yolo_clean_map = evaluate_coco_predictions(res_clean["yolo_preds"], gt_list)["mAP@50"]
        yolo_adv_map = evaluate_coco_predictions(res_eqf["yolo_preds"], gt_list)["mAP@50"]

        # Đánh giá thêm YOLOv8 Dispersed (TOG-style) & Daedalus-Flood (Wang et al.) với cùng k_fake_yolo
        res_yolo_disp = run_streaming_condition_eval(
            model=yolo_model, dataloader=dataloader, condition="Targeted_Fabrication",
            gt_list=gt_list, target_class_idx=target_class_idx, steps=pgd_steps,
            device=device, detector_backend="yolo", yolo_attack_mode="dispersed",
            k_fake_yolo=k_fake_yolo, desc=f"Seed {seed} [YOLO-Dispersed]",
            image_ids=cohort["image_ids"], random_start=random_start,
            pgd_seed=seed if random_start else None,
        )
        res_yolo_daed = run_streaming_condition_eval(
            model=yolo_model, dataloader=dataloader, condition="Targeted_Fabrication",
            gt_list=gt_list, target_class_idx=target_class_idx, steps=pgd_steps,
            device=device, detector_backend="yolo", yolo_attack_mode="daedalus",
            k_fake_yolo=k_fake_yolo, desc=f"Seed {seed} [YOLO-Daedalus]",
            image_ids=cohort["image_ids"], random_start=random_start,
            pgd_seed=seed if random_start else None,
        )

        seed_yolo_metrics: Dict[str, Any] = {
            "Clean": {
                "mAP50": float(yolo_clean_map),
                "active_mean": float(np.mean([m["active"] for m in res_clean["yolo_matched"]])),
                "precision_mean": float(np.mean([m["precision"] for m in res_clean["yolo_matched"]])),
                "recall_mean": float(np.mean([m["recall"] for m in res_clean["yolo_matched"]])),
            },
            "Targeted_Fabrication": {
                "attack_mode": "localized",
                "k_fake_anchors": int(k_fake_yolo),
                "mAP50": float(yolo_adv_map),
                "pre_nms_mean": float(np.mean(res_eqf["yolo_pre_nms"])),
                "post_nms_mean": float(np.mean(res_eqf["yolo_post_nms"])),
                "nms_rejection_rate_mean": float((1.0 - np.mean(res_eqf["yolo_post_nms"]) / max(np.mean(res_eqf["yolo_pre_nms"]), 1.0)) * 100.0),
                "phantoms_mean": float(np.mean([m["phantoms"] for m in res_eqf["yolo_matched"]])),
                "precision_mean": float(np.mean([m["precision"] for m in res_eqf["yolo_matched"]])),
                "recall_mean": float(np.mean([m["recall"] for m in res_eqf["yolo_matched"]])),
                "asr_fab_pct": float(np.mean([m["is_asr"] for m in res_eqf["yolo_matched"]]) * 100.0),
            },
            "Targeted_Dispersed_TOG": {
                "attack_mode": "dispersed",
                "k_fake_anchors": int(k_fake_yolo),
                "mAP50": float(res_yolo_disp["mAP50_operational"]),
                "pre_nms_mean": float(np.mean(res_yolo_disp["yolo_pre_nms"])),
                "post_nms_mean": float(np.mean(res_yolo_disp["yolo_post_nms"])),
                "nms_rejection_rate_mean": float(res_yolo_disp["yolo_rejection_rate_mean"]),
                "phantoms_mean": float(res_yolo_disp["phantoms_mean"]),
                "precision_mean": float(res_yolo_disp["precision_mean"]),
                "recall_mean": float(res_yolo_disp["recall_mean"]),
                "asr_fab_pct": float(res_yolo_disp["asr_fab_pct"]),
            },
            "Targeted_Daedalus": {
                "attack_mode": "daedalus",
                "k_fake_anchors": int(k_fake_yolo),
                "mAP50": float(res_yolo_daed["mAP50_operational"]),
                "pre_nms_mean": float(np.mean(res_yolo_daed["yolo_pre_nms"])),
                "post_nms_mean": float(np.mean(res_yolo_daed["yolo_post_nms"])),
                "nms_rejection_rate_mean": float(res_yolo_daed["yolo_rejection_rate_mean"]),
                "phantoms_mean": float(res_yolo_daed["phantoms_mean"]),
                "precision_mean": float(res_yolo_daed["precision_mean"]),
                "recall_mean": float(res_yolo_daed["recall_mean"]),
                "asr_fab_pct": float(res_yolo_daed["asr_fab_pct"]),
            },
        }

        # Tùy chọn YOLOv10 (NMS-free CNN) nếu có checkpoint
        seed_yolo10_metrics: Optional[Dict[str, Any]] = None
        if yolo_nms_free_model is not None:
            res_y10_clean = run_streaming_condition_eval(
                model=yolo_nms_free_model, dataloader=dataloader, condition="Clean",
                gt_list=gt_list, target_class_idx=target_class_idx, device=device,
                detector_backend="yolo", desc=f"Seed {seed} [YOLOv10-Clean]", image_ids=cohort["image_ids"],
            )
            res_y10_adv = run_streaming_condition_eval(
                model=yolo_nms_free_model, dataloader=dataloader, condition="Targeted_Fabrication",
                gt_list=gt_list, target_class_idx=target_class_idx, steps=pgd_steps, device=device,
                detector_backend="yolo", yolo_attack_mode="localized", k_fake_yolo=k_fake_yolo,
                desc=f"Seed {seed} [YOLOv10-Adv]", image_ids=cohort["image_ids"],
                random_start=random_start, pgd_seed=seed if random_start else None,
            )
            seed_yolo10_metrics = {
                "Clean": {"mAP50": float(res_y10_clean["mAP50_operational"]), "active_mean": float(res_y10_clean["active_mean"])},
                "Targeted_Fabrication": {
                    "mAP50": float(res_y10_adv["mAP50_operational"]),
                    "phantoms_mean": float(res_y10_adv["phantoms_mean"]),
                    "precision_mean": float(res_y10_adv["precision_mean"]),
                    "asr_fab_pct": float(res_y10_adv["asr_fab_pct"]),
                },
            }

        # 7. Đánh giá 8 cơ chế phòng thủ công bằng (Fair Unified Decoding + Isolated Latency)
        defenses_results = evaluate_defenses_suite(
            clean_logits=clean_logits,
            clean_boxes=clean_boxes,
            eqf_logits=eqf_logits,
            eqf_boxes=eqf_boxes,
            dqf_logits=dqf_logits,
            dqf_boxes=dqf_boxes,
            gt_list=gt_list,
            nominal_clean_active_mean=seed_rtdetr_metrics["Clean"]["active_mean"],
            nominal_clean_map50=seed_rtdetr_metrics["Clean"]["mAP50_operational"],
            raw_eqf_phantoms_mean=seed_rtdetr_metrics["EQF"]["phantoms_mean"],
            raw_dqf_phantoms_mean=seed_rtdetr_metrics["DQF"]["phantoms_mean"],
            target_cls=target_class_idx,
        )

        del clean_logits, clean_boxes, eqf_logits, eqf_boxes, dqf_logits, dqf_boxes
        del res_clean, res_noise, res_pgd, res_tog, res_daed, res_eqf, res_dqf, res_yolo_disp, res_yolo_daed
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        seed_entry: Dict[str, Any] = {
            "seed": seed,
            "n_samples": len(gt_list),
            "rtdetr_metrics": seed_rtdetr_metrics,
            "yolov8_metrics": seed_yolo_metrics,
            "defenses": defenses_results,
        }
        if seed_yolo10_metrics is not None:
            seed_entry["yolov10_nms_free_metrics"] = seed_yolo10_metrics
        all_seed_results.append(seed_entry)

    # ==========================================================================
    # Tổng hợp đa hạt giống (Sample SD ddof=1)
    # ==========================================================================
    rtdetr_aggregated: Dict[str, Any] = {}
    for c in conditions:
        map_b = [r["rtdetr_metrics"][c]["mAP50_benchmark"] for r in all_seed_results]
        map_o = [r["rtdetr_metrics"][c]["mAP50_operational"] for r in all_seed_results]
        pht = [r["rtdetr_metrics"][c]["phantoms_mean"] for r in all_seed_results]
        prec = [r["rtdetr_metrics"][c]["precision_mean"] for r in all_seed_results]
        rec = [r["rtdetr_metrics"][c]["recall_mean"] for r in all_seed_results]
        act = [r["rtdetr_metrics"][c]["active_mean"] for r in all_seed_results]
        asr = [r["rtdetr_metrics"][c]["asr_fab_pct"] for r in all_seed_results]
        displ = [r["rtdetr_metrics"][c]["displacement_rate_mean"] for r in all_seed_results]

        rtdetr_aggregated[c] = {
            "mAP50_bench_mean": float(np.mean(map_b)),
            "mAP50_bench_std": _sample_std(map_b),
            "mAP50_oper_mean": float(np.mean(map_o)),
            "mAP50_oper_std": _sample_std(map_o),
            "phantoms_mean": float(np.mean(pht)),
            "phantoms_std": _sample_std(pht),
            "precision_mean": float(np.mean(prec)),
            "precision_std": _sample_std(prec),
            "recall_mean": float(np.mean(rec)),
            "recall_std": _sample_std(rec),
            "active_mean": float(np.mean(act)),
            "active_std": _sample_std(act),
            "asr_fab_mean": float(np.mean(asr)),
            "asr_fab_std": _sample_std(asr),
            "displacement_mean": float(np.mean(displ)),
            "displacement_std": _sample_std(displ),
            "latency_mean": float(rtdetr_latency["mean_ms"]),
            "latency_std": float(rtdetr_latency["std_ms"]),
        }

    # Tính tự động mức suy giảm mAP tuyệt đối (pp) & tương đối (%) — ZERO hardcode
    clean_oper_mean = rtdetr_aggregated["Clean"]["mAP50_oper_mean"]
    for c in conditions:
        if c == "Clean":
            continue
        c_oper = rtdetr_aggregated[c]["mAP50_oper_mean"]
        rtdetr_aggregated[c]["mAP50_drop_pp"] = round(c_oper - clean_oper_mean, 2)
        rtdetr_aggregated[c]["mAP50_drop_rel_pct"] = round(
            ((c_oper - clean_oper_mean) / max(clean_oper_mean, 1e-6)) * 100.0, 1
        )

    s3_list = [r["rtdetr_metrics"]["EQF"]["pyramid_distribution"]["S3_pct"] for r in all_seed_results]
    s4_list = [r["rtdetr_metrics"]["EQF"]["pyramid_distribution"]["S4_pct"] for r in all_seed_results]
    s5_list = [r["rtdetr_metrics"]["EQF"]["pyramid_distribution"]["S5_pct"] for r in all_seed_results]
    rtdetr_aggregated["EQF"]["pyramid_distribution"] = {
        "S3_pct_mean": float(np.mean(s3_list)),
        "S4_pct_mean": float(np.mean(s4_list)),
        "S5_pct_mean": float(np.mean(s5_list)),
    }

    yolo_nms_rej = [r["yolov8_metrics"]["Targeted_Fabrication"]["nms_rejection_rate_mean"] for r in all_seed_results]
    yolo_disp_pht = [r["yolov8_metrics"]["Targeted_Dispersed_TOG"]["phantoms_mean"] for r in all_seed_results]
    yolo_aggregated: Dict[str, Any] = {
        "Clean": {
            "mAP50_mean": float(np.mean([r["yolov8_metrics"]["Clean"]["mAP50"] for r in all_seed_results])),
            "mAP50_std": _sample_std([r["yolov8_metrics"]["Clean"]["mAP50"] for r in all_seed_results]),
            "active_mean": float(np.mean([r["yolov8_metrics"]["Clean"]["active_mean"] for r in all_seed_results])),
            "active_std": _sample_std([r["yolov8_metrics"]["Clean"]["active_mean"] for r in all_seed_results]),
            "precision_mean": float(np.mean([r["yolov8_metrics"]["Clean"]["precision_mean"] for r in all_seed_results])),
            "precision_std": _sample_std([r["yolov8_metrics"]["Clean"]["precision_mean"] for r in all_seed_results]),
            "latency_mean": float(yolo_latency["mean_ms"]),
        },
        "Targeted_Fabrication": {
            "attack_mode": "localized",
            "k_fake_anchors": int(k_fake_yolo),
            "mAP50_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["mAP50"] for r in all_seed_results])),
            "mAP50_std": _sample_std([r["yolov8_metrics"]["Targeted_Fabrication"]["mAP50"] for r in all_seed_results]),
            "pre_nms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["pre_nms_mean"] for r in all_seed_results])),
            "pre_nms_std": _sample_std([r["yolov8_metrics"]["Targeted_Fabrication"]["pre_nms_mean"] for r in all_seed_results]),
            "post_nms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["post_nms_mean"] for r in all_seed_results])),
            "post_nms_std": _sample_std([r["yolov8_metrics"]["Targeted_Fabrication"]["post_nms_mean"] for r in all_seed_results]),
            "nms_rejection_mean": float(np.mean(yolo_nms_rej)),
            "nms_rejection_std": _sample_std(yolo_nms_rej),
            "phantoms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["phantoms_mean"] for r in all_seed_results])),
            "phantoms_std": _sample_std([r["yolov8_metrics"]["Targeted_Fabrication"]["phantoms_mean"] for r in all_seed_results]),
            "precision_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["precision_mean"] for r in all_seed_results])),
            "recall_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["recall_mean"] for r in all_seed_results])),
            "asr_fab_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Fabrication"]["asr_fab_pct"] for r in all_seed_results])),
            "latency_mean": float(yolo_latency["mean_ms"]),
        },
        "Targeted_Dispersed_TOG": {
            "attack_mode": "dispersed",
            "k_fake_anchors": int(k_fake_yolo),
            "mAP50_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Dispersed_TOG"]["mAP50"] for r in all_seed_results])),
            "mAP50_std": _sample_std([r["yolov8_metrics"]["Targeted_Dispersed_TOG"]["mAP50"] for r in all_seed_results]),
            "phantoms_mean": float(np.mean(yolo_disp_pht)),
            "phantoms_std": _sample_std(yolo_disp_pht),
            "nms_rejection_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Dispersed_TOG"]["nms_rejection_rate_mean"] for r in all_seed_results])),
            "asr_fab_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Dispersed_TOG"]["asr_fab_pct"] for r in all_seed_results])),
        },
        "Targeted_Daedalus": {
            "attack_mode": "daedalus",
            "k_fake_anchors": int(k_fake_yolo),
            "mAP50_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["mAP50"] for r in all_seed_results])),
            "mAP50_std": _sample_std([r["yolov8_metrics"]["Targeted_Daedalus"]["mAP50"] for r in all_seed_results]),
            "pre_nms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["pre_nms_mean"] for r in all_seed_results])),
            "post_nms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["post_nms_mean"] for r in all_seed_results])),
            "nms_rejection_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["nms_rejection_rate_mean"] for r in all_seed_results])),
            "phantoms_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["phantoms_mean"] for r in all_seed_results])),
            "phantoms_std": _sample_std([r["yolov8_metrics"]["Targeted_Daedalus"]["phantoms_mean"] for r in all_seed_results]),
            "asr_fab_mean": float(np.mean([r["yolov8_metrics"]["Targeted_Daedalus"]["asr_fab_pct"] for r in all_seed_results])),
            "latency_mean": float(yolo_latency["mean_ms"]),
        },
    }

    def_aggregated: List[Dict[str, Any]] = []
    num_defs = len(all_seed_results[0]["defenses"])
    for d_idx in range(num_defs):
        d_name = all_seed_results[0]["defenses"][d_idx]["name"]
        def_aggregated.append({
            "name": d_name,
            "decode_mode": all_seed_results[0]["defenses"][d_idx].get("decode_mode", "per_query_max"),
            "eqf_rejection_mean": float(np.mean([r["defenses"][d_idx]["eqf_rejection_pct"] for r in all_seed_results])),
            "eqf_rejection_std": _sample_std([r["defenses"][d_idx]["eqf_rejection_pct"] for r in all_seed_results]),
            "dqf_rejection_mean": float(np.mean([r["defenses"][d_idx]["dqf_rejection_pct"] for r in all_seed_results])),
            "dqf_rejection_std": _sample_std([r["defenses"][d_idx]["dqf_rejection_pct"] for r in all_seed_results]),
            "surviving_eqf_mean": float(np.mean([r["defenses"][d_idx]["surviving_eqf"] for r in all_seed_results])),
            "surviving_eqf_std": _sample_std([r["defenses"][d_idx]["surviving_eqf"] for r in all_seed_results]),
            "surviving_dqf_mean": float(np.mean([r["defenses"][d_idx]["surviving_dqf"] for r in all_seed_results])),
            "surviving_dqf_std": _sample_std([r["defenses"][d_idx]["surviving_dqf"] for r in all_seed_results]),
            "post_defense_asr_eqf_mean": float(np.mean([r["defenses"][d_idx]["post_defense_asr_eqf"] for r in all_seed_results])),
            "post_defense_asr_dqf_mean": float(np.mean([r["defenses"][d_idx]["post_defense_asr_dqf"] for r in all_seed_results])),
            "clean_retention_mean": float(np.mean([r["defenses"][d_idx]["clean_retention_pct"] for r in all_seed_results])),
            "clean_retention_std": _sample_std([r["defenses"][d_idx]["clean_retention_pct"] for r in all_seed_results]),
            "clean_map50_mean": float(np.mean([r["defenses"][d_idx]["clean_map50"] for r in all_seed_results])),
            "clean_map50_shift_mean": float(np.mean([r["defenses"][d_idx]["clean_map50_shift"] for r in all_seed_results])),
            "clean_map50_shift_std": _sample_std([r["defenses"][d_idx]["clean_map50_shift"] for r in all_seed_results]),
            "isolated_filter_latency_clean_ms": float(np.mean([r["defenses"][d_idx]["isolated_filter_latency_clean_ms"] for r in all_seed_results])),
            "isolated_filter_latency_eqf_ms": float(np.mean([r["defenses"][d_idx]["isolated_filter_latency_eqf_ms"] for r in all_seed_results])),
            "cpu_latency_mean": float(np.mean([r["defenses"][d_idx]["cpu_latency_ms"] for r in all_seed_results])),
            "cpu_latency_std": _sample_std([r["defenses"][d_idx]["cpu_latency_ms"] for r in all_seed_results]),
        })

    # ==========================================================================
    # Thống kê 2 tầng chuẩn Paper 1 (Tier 1 Across-Seed + Tier 2 Per-Image Wilcoxon & Bootstrap)
    # ==========================================================================
    rtdetr_nms_rej = [r["defenses"][1]["eqf_rejection_pct"] for r in all_seed_results]
    eqf_displ = [r["rtdetr_metrics"]["EQF"]["displacement_rate_mean"] for r in all_seed_results]
    untarg_displ = [r["rtdetr_metrics"]["Untargeted_PGD"]["displacement_rate_mean"] for r in all_seed_results]
    rtdetr_pht = [r["rtdetr_metrics"]["EQF"]["phantoms_mean"] for r in all_seed_results]
    yolo_pht = [r["yolov8_metrics"]["Targeted_Fabrication"]["phantoms_mean"] for r in all_seed_results]

    nms_test = _paired_t_summary(np.array(rtdetr_nms_rej) - np.array(yolo_nms_rej))
    displacement_test = _paired_t_summary(np.array(eqf_displ) - np.array(untarg_displ))
    phantom_test = _paired_t_summary(np.array(rtdetr_pht) - np.array(yolo_pht))

    holm_seed_p = holm_bonferroni_adjust({
        "nms": nms_test["p_value"],
        "displ": displacement_test["p_value"],
        "pht": phantom_test["p_value"],
    })

    # Tier 2: Image-level non-parametric paired tests (Wilcoxon + r_rb + Bootstrap 95% CI)
    two_tier_displacement = evaluate_multiseed_statistical_evidence(
        baseline_per_image_by_seed=untarg_displ_by_seed,
        comparison_per_image_by_seed=eqf_displ_by_seed,
        n_boot=5000,
    )
    two_tier_phantom_vs_clean = evaluate_multiseed_statistical_evidence(
        baseline_per_image_by_seed=clean_pht_by_seed,
        comparison_per_image_by_seed=eqf_pht_by_seed,
        n_boot=5000,
    )
    two_tier_phantom_vs_yolo = evaluate_multiseed_statistical_evidence(
        baseline_per_image_by_seed=yolo_pht_by_seed,
        comparison_per_image_by_seed=eqf_pht_by_seed,
        n_boot=5000,
    )

    def p_text(value: Optional[float]) -> Optional[str]:
        return None if value is None else f"{value:.5g}"

    statistical_tests = {
        "yolo_vs_rtdetr_nms_rejection": {
            "yolo_nms_mean": float(np.mean(yolo_nms_rej)),
            "rtdetr_nms_mean": float(np.mean(rtdetr_nms_rej)),
            "t_statistic": nms_test["t_statistic"],
            "df": nms_test["df"],
            "p_value": nms_test["p_value"],
            "p_value_formatted": p_text(nms_test["p_value"]),
            "p_value_holm": holm_seed_p["nms"],
            "test_type": nms_test["test_type"],
        },
        "eqf_vs_untargeted_displacement": {
            "eqf_displacement_mean": float(np.mean(eqf_displ)),
            "untargeted_displacement_mean": float(np.mean(untarg_displ)),
            "marginal_bottleneck_displacement_pp": float(np.mean(eqf_displ) - np.mean(untarg_displ)),
            "t_statistic": displacement_test["t_statistic"],
            "df": displacement_test["df"],
            "p_value": displacement_test["p_value"],
            "p_value_formatted": p_text(displacement_test["p_value"]),
            "p_value_holm": holm_seed_p["displ"],
            "test_type": displacement_test["test_type"],
            "two_tier_image_level": two_tier_displacement,
        },
        "rtdetr_vs_yolo_phantom_inflation": {
            "rtdetr_phantoms_mean": float(np.mean(rtdetr_pht)),
            "yolo_phantoms_mean": float(np.mean(yolo_pht)),
            "inflation_difference": float(np.mean(rtdetr_pht) - np.mean(yolo_pht)),
            "t_statistic": phantom_test["t_statistic"],
            "df": phantom_test["df"],
            "p_value": phantom_test["p_value"],
            "p_value_formatted": p_text(phantom_test["p_value"]),
            "p_value_holm": holm_seed_p["pht"],
            "test_type": phantom_test["test_type"],
            "two_tier_image_level": two_tier_phantom_vs_yolo,
        },
        "eqf_vs_clean_phantom_two_tier": two_tier_phantom_vs_clean,
        "family_wise_error_control": "Holm-Bonferroni across planned contrasts (alpha=0.05) + Two-Tier Per-Image Wilcoxon & Bootstrap",
    }

    result_payload: Dict[str, Any] = {
        "rtdetr_aggregated": rtdetr_aggregated,
        "yolov8_aggregated": yolo_aggregated,
        "defenses_aggregated": def_aggregated,
        "table4_defenses": def_aggregated,
        "statistical_tests": statistical_tests,
        "per_seed_results": all_seed_results,
        "latency_stats": rtdetr_latency,
        "metadata": {
            "cohort_seeds": [int(value) for value in seeds],
            "seed_semantics": (
                "random COCO cohort sampling + PGD random start" if random_start
                else "random COCO cohort sampling; pretrained detector weights are fixed"
            ),
            "rtdetr_checkpoint": resolved_model,
            "model_tag": m_tag,
            "img_size": img_size,
            "pgd_steps": int(pgd_steps),
            "k_fake_eqf": int(k_fake_eqf),
            "k_fake_yolo": int(k_fake_yolo),
            "yolo_checkpoint": str(actual_yolo_path),
            "yolo_checkpoint_sha256": compute_sha256_file(actual_yolo_path),
            "yolo_latency": yolo_latency,
            "yolov10_nms_free_enabled": yolo_nms_free_model is not None,
        },
    }

    # Lưu tự động chuẩn cấu trúc Paper 1: raw_csv/ và summary_json/
    raw_csv_dir = (Path(output_dir) / "raw_csv") if output_dir else get_raw_csv_dir()
    summary_dir = (Path(output_dir) / "summary_json") if output_dir else get_summary_json_dir()
    save_dicts_to_csv(per_image_csv_rows, raw_csv_dir / f"stage1_multiseed_per_image_{m_tag}.csv")
    save_dicts_to_csv(per_image_csv_rows, raw_csv_dir / "stage1_multiseed_per_image.csv")
    save_json(result_payload, summary_dir / "table1_multiseed_benchmark.json")

    return result_payload
