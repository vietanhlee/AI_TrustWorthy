# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.engines.defense_engine
Mục đích: Động cơ đánh giá chuyên sâu phòng thủ Task 4 (Table 4 & Adaptive Robustness):
  1. Đánh giá 8 cơ chế hậu xử lý công bằng (Fair Unified Decoding + Isolated Filter Overhead):
     No Defense, Standard NMS, DIoU-NMS, Soft-NMS, Containment-NMS, Threshold Elevation, DBSCAN, SQD-Filter.
  2. Quét đường biên Pareto (Pareto Frontier Sweeps):
     - SQD-Filter radius d_thresh in {0.05, 0.08, 0.10, 0.15, 0.20}.
     - Containment-NMS iomin_thresh in {0.30, 0.50, 0.70}.
  3. Đánh giá Tấn Công Thích Ứng Có Kiểm Soát (Controlled 2x2 Adaptive Ablation):
     Tách bạch hiệu ứng loss đẩy khoảng cách (DC_EQF vs EQF/DQF) khỏi hiệu ứng tăng bước lặp (T=8 vs T=30):
       - DQF (T=8) vs DC_DQF (T=8, lambda_disp=0.50)
       - DQF (T=30) vs DC_DQF (T=30, lambda_disp=0.50)
     Đảm bảo kẻ tấn công thích ứng được đánh giá ở CÙNG ngân sách T và ngân sách mở rộng!
  4. Đánh giá Input Pre-Processing Defenses (JPEG, Gaussian Blur, Median, Bit-Depth)
     trên CẢ ảnh sạch (đo chính xác clean mAP drop) lẫn ảnh tấn công.
  - Tuyệt đối ZERO hardcode chuỗi số liệu cũ.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from transformers import RTDetrForObjectDetection

from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    load_flexible_coco_cohort,
)
from paper_2_phantom_fabrication.core.hardware import detect_hardware
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.defenses.baseline_defenses import (
    BitDepthReductionDefense,
    GaussianBlurDefense,
    JPEGCompressionDefense,
    MedianFilterDefense,
    apply_defense_to_predictions,
    evaluate_defense_pareto_sweeps,
    evaluate_defenses_suite,
)
from paper_2_phantom_fabrication.experiments.config import (
    ADAPTIVE_DISPERSION_WEIGHT,
    CONTAINMENT_PARETO_THRESHOLDS,
    DEFAULT_SQD_DIST_THRESH,
    SQD_PARETO_RADII,
    get_adv_cache_dir,
    get_img_size,
    get_model_name,
    get_model_tag,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
)
from paper_2_phantom_fabrication.experiments.streaming_evaluator import (
    get_cohort_dataloader,
    run_streaming_condition_eval,
)
from paper_2_phantom_fabrication.utils.io_helpers import save_dicts_to_csv, save_json

logger = logging.getLogger("DefenseEngine")


def run_comprehensive_defense_evaluation(
    image_folder: Union[str, Path],
    annotations_path: Optional[Union[str, Path]] = None,
    n_samples: int = 0,
    device: Optional[torch.device] = None,
    hw_info: Optional[Dict[str, Any]] = None,
    batch_size: int = 8,
    cache_dir: Optional[Union[str, Path]] = None,
    skip_cache_gen: bool = False,
    force_recompute: bool = False,
    model_name: Optional[str] = None,
    target_class_idx: int = 1,
    seed: int = 42,
    random_start: bool = False,
    adaptive_steps_high: int = 30,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Thực thi đánh giá phòng thủ toàn diện, Pareto sweep và Controlled Adaptive Attack (Table 4)."""
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    disk_free_gb = shutil.disk_usage(cdir).free / (1024 ** 3)
    if disk_free_gb < 3.5:
        logger.warning(f"[DISK SAFE] Ổ đĩa trống ({disk_free_gb:.2f} GB < 3.5 GB) -> On-The-Fly GPU streaming.")
        skip_cache_gen = True

    if hw_info is None:
        hw_info = detect_hardware("auto" if device is None else str(device))
    if device is None:
        device = torch.device(hw_info["primary_device"])

    resolved_model = resolve_model_name(model_name or get_model_name())
    m_tag = get_model_tag(resolved_model)
    img_size = int(get_img_size())

    img_folder = Path(image_folder).resolve()
    ann_file = discover_coco_annotations(img_folder, annotations_path)

    logger.info("=" * 80)
    logger.info(f"KHỞI CHẠY TASK 4: DEFENSE SUITE, PARETO & CONTROLLED ADAPTIVE | Model={resolved_model} | N={n_samples}")
    logger.info("=" * 80)

    cohort = load_flexible_coco_cohort(
        img_folder, ann_file, n_samples=n_samples, seed=seed, img_size=img_size, preload_images=False
    )
    dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)
    gt_list = cohort["gt_list"]

    raw_model = load_detr_family_model(resolved_model, device=device)
    model = torch.nn.DataParallel(raw_model) if (hw_info.get("num_gpus", 0) > 1 and device.type == "cuda") else raw_model

    # 1. Đánh giá Clean, EQF, DQF
    logger.info("  [1/5] Đánh giá Clean, EQF, DQF...")
    clean_res = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="Clean",
        target_class_idx=target_class_idx, save_logits_and_boxes=True, cache_dir=cdir,
        device=device, detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, model_tag=m_tag,
    )
    eqf_res = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="EQF",
        target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
        attack_steps=8, save_logits_and_boxes=True, cache_dir=cdir, device=device,
        detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
    )
    dqf_res = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="DQF",
        target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
        attack_steps=8, save_logits_and_boxes=True, cache_dir=cdir, device=device,
        detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
    )

    clean_logits, clean_boxes = clean_res["logits"], clean_res["pred_boxes"]
    eqf_logits, eqf_boxes = eqf_res["logits"], eqf_res["pred_boxes"]
    dqf_logits, dqf_boxes = dqf_res["logits"], dqf_res["pred_boxes"]

    # 2. Đánh giá 8 cơ chế phòng thủ công bằng (Fair Unified Decoding + Isolated Filter Overhead)
    logger.info("  [2/5] Đánh giá 8 cơ chế phòng thủ Bảng 4 (Fair Unified Timing)...")
    table4_defenses = evaluate_defenses_suite(
        clean_logits=clean_logits, clean_boxes=clean_boxes,
        eqf_logits=eqf_logits, eqf_boxes=eqf_boxes,
        dqf_logits=dqf_logits, dqf_boxes=dqf_boxes,
        gt_list=gt_list,
        nominal_clean_active_mean=clean_res["active_mean"],
        nominal_clean_map50=clean_res["mAP50_operational"],
        raw_eqf_phantoms_mean=eqf_res["phantoms_mean"],
        raw_dqf_phantoms_mean=dqf_res["phantoms_mean"],
        target_cls=target_class_idx,
    )

    # 3. Quét đường biên Pareto cho SQD-Filter & Containment-NMS
    logger.info("  [3/5] Quét đường biên Pareto (SQD radii & Containment IoMin thresholds)...")
    pareto_sweeps = evaluate_defense_pareto_sweeps(
        clean_logits=clean_logits, clean_boxes=clean_boxes,
        eqf_logits=eqf_logits, eqf_boxes=eqf_boxes,
        dqf_logits=dqf_logits, dqf_boxes=dqf_boxes,
        gt_list=gt_list,
        nominal_clean_active_mean=clean_res["active_mean"],
        nominal_clean_map50=clean_res["mAP50_operational"],
        raw_eqf_phantoms_mean=eqf_res["phantoms_mean"],
        raw_dqf_phantoms_mean=dqf_res["phantoms_mean"],
        sqd_radii=SQD_PARETO_RADII,
        containment_thresholds=CONTAINMENT_PARETO_THRESHOLDS,
        target_cls=target_class_idx,
    )

    # 4. Controlled 2x2 Adaptive Attack Ablation: tách bạch loss (DC vs Standard) khỏi budget (T=8 vs T_high) cho cả EQF và DQF
    logger.info(f"  [4/5] Đánh giá Controlled Adaptive Attack (T=8 vs T={adaptive_steps_high}, DC vs EQF/DQF)...")
    adaptive_matrix: Dict[str, Any] = {}
    adaptive_configs = [
        ("EQF_T8", "EQF", 8, 0.0),
        ("DC_EQF_T8", "DC_EQF", 8, ADAPTIVE_DISPERSION_WEIGHT),
        (f"EQF_T{adaptive_steps_high}", "EQF", int(adaptive_steps_high), 0.0),
        (f"DC_EQF_T{adaptive_steps_high}", "DC_EQF", int(adaptive_steps_high), ADAPTIVE_DISPERSION_WEIGHT),
        ("DQF_T8", "DQF", 8, 0.0),
        ("DC_DQF_T8", "DC_DQF", 8, ADAPTIVE_DISPERSION_WEIGHT),
        (f"DQF_T{adaptive_steps_high}", "DQF", int(adaptive_steps_high), 0.0),
        (f"DC_DQF_T{adaptive_steps_high}", "DC_DQF", int(adaptive_steps_high), ADAPTIVE_DISPERSION_WEIGHT),
    ]
    for cfg_name, atk_name, n_st, lam_d in adaptive_configs:
        out_a = run_streaming_condition_eval(
            model=model, dataloader=dataloader, cohort=cohort, condition_type=atk_name,
            target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
            attack_steps=n_st, save_logits_and_boxes=True, cache_dir=cdir, device=device,
            detector_backend="rtdetr", skip_cache_gen=True, force_recompute=True, model_tag=m_tag,
            lambda_disp=lam_d, dist_thresh=DEFAULT_SQD_DIST_THRESH,
            random_start=random_start, pgd_seed=seed if random_start else None,
        )
        sqd_preds, _ = apply_defense_to_predictions(
            out_a["logits"], out_a["pred_boxes"], defense_type="sqd", score_th=0.35,
            kwargs={"dist_thresh": DEFAULT_SQD_DIST_THRESH},
        )
        sqd_m = [
            match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_list[i]["boxes_xyxy"], gt_list[i]["labels"], target_cls=target_class_idx)
            for i, p in enumerate(sqd_preds)
        ]
        surv_sqd = float(np.mean([m["phantoms"] for m in sqd_m]))
        asr_sqd = float(np.mean([m["is_asr"] for m in sqd_m]) * 100.0)
        raw_pht = float(out_a["phantoms_mean"])
        adaptive_matrix[cfg_name] = {
            "attack": atk_name,
            "steps": int(n_st),
            "lambda_disp": float(lam_d),
            "raw_phantoms_mean": round(raw_pht, 3),
            "raw_asr_1_pct": round(float(out_a["asr_1_pct"]), 2),
            "post_sqd_surviving_phantoms": round(surv_sqd, 3),
            "post_sqd_rejection_pct": round(float(np.clip((1.0 - surv_sqd / max(raw_pht, 1e-6)) * 100.0, 0.0, 100.0)), 2),
            "post_sqd_asr_1_pct": round(asr_sqd, 2),
        }

    # 5. Input Pre-Processing Defenses trên CẢ Clean lẫn DQF (đo chính xác clean accuracy penalty!)
    logger.info("  [5/5] Đánh giá Input Pre-Processing Defenses trên cả Clean và DQF...")
    baselines = {
        "JPEG_Quality75": JPEGCompressionDefense(quality=75),
        "Gaussian_Blur": GaussianBlurDefense(kernel_size=5, sigma=1.0),
        "Median_Filter": MedianFilterDefense(kernel_size=3),
        "BitDepth_4bit": BitDepthReductionDefense(bits=4),
    }
    input_trans_results: Dict[str, Any] = {}
    nominal_clean_map = float(clean_res["mAP50_operational"])
    for b_name, b_obj in baselines.items():
        clean_b = run_streaming_condition_eval(
            model=model, dataloader=dataloader, cohort=cohort, condition_type="Clean",
            target_class_idx=target_class_idx, cache_dir=cdir, device=device,
            detector_backend="rtdetr", preprocessor=b_obj, skip_cache_gen=True, model_tag=m_tag,
        )
        adv_b = run_streaming_condition_eval(
            model=model, dataloader=dataloader, cohort=cohort, condition_type="DQF",
            target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
            attack_steps=8, cache_dir=cdir, device=device, detector_backend="rtdetr",
            preprocessor=b_obj, skip_cache_gen=skip_cache_gen, model_tag=m_tag,
        )
        b_match = match_detections_against_gt(adv_b["raw_detections"], gt_list, iou_threshold=0.5, target_cls=target_class_idx)
        c_map = float(clean_b["metrics"]["mAP@50"])
        input_trans_results[b_name] = {
            "clean_mAP50": round(c_map, 2),
            "clean_mAP50_shift_pp": round(c_map - nominal_clean_map, 2),
            "adv_mAP50": round(float(adv_b["metrics"]["mAP@50"]), 2),
            "fp_count": int(b_match["total_fp"]),
            "tp_count": int(b_match["total_tp"]),
            "phantoms": int(b_match.get("total_phantoms", 0)),
            "asr_1_pct": round(float(b_match.get("asr_1_pct", 0.0)), 2),
            "precision": round(float(b_match["precision"]) * 100.0, 2),
            "recall": round(float(b_match["recall"]) * 100.0, 2),
        }

    # Đối chiếu động SQD-Filter vs Threshold Elevation (ZERO hardcode!)
    sqd_row = next((d for d in table4_defenses if "SQD" in d["name"]), {})
    thresh_row = next((d for d in table4_defenses if "Threshold Elevation" in d["name"]), {})
    fair_comparison: Dict[str, Any] = {}
    if sqd_row and thresh_row:
        ret_diff = round(float(sqd_row["clean_retention_pct"]) - float(thresh_row["clean_retention_pct"]), 2)
        map_diff = round(float(sqd_row["clean_map50_shift"]) - float(thresh_row["clean_map50_shift"]), 2)
        eqf_diff = round(float(sqd_row["eqf_rejection_pct"]) - float(thresh_row["eqf_rejection_pct"]), 2)
        dqf_diff = round(float(sqd_row["dqf_rejection_pct"]) - float(thresh_row["dqf_rejection_pct"]), 2)
        fair_comparison = {
            "sqd_filter": sqd_row,
            "threshold_elevation": thresh_row,
            "clean_retention_diff_pp": ret_diff,
            "clean_map50_shift_diff_pp": map_diff,
            "eqf_rejection_diff_pp": eqf_diff,
            "dqf_rejection_diff_pp": dqf_diff,
        }

    result_payload = {
        "metadata": {
            "model": resolved_model,
            "model_tag": m_tag,
            "n_images": len(gt_list),
            "cohort_seed": int(seed),
            "nominal_clean_mAP50": round(nominal_clean_map, 2),
        },
        "table4_defenses": table4_defenses,
        "pareto_sweeps": pareto_sweeps,
        "controlled_adaptive_ablation": adaptive_matrix,
        "sqd_vs_threshold_fair_comparison": fair_comparison,
        "input_transformations": input_trans_results,
    }

    # Lưu per-defense summary CSV & JSON chuẩn Paper 1
    raw_csv_dir = (Path(output_dir) / "raw_csv") if output_dir else get_raw_csv_dir()
    summary_dir = (Path(output_dir) / "summary_json") if output_dir else get_summary_json_dir()
    save_dicts_to_csv(table4_defenses, raw_csv_dir / "stage4_defense_summary.csv")
    save_json(result_payload, summary_dir / "table4_defense_evaluation.json")

    return result_payload
