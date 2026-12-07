# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.engines.downstream_engine
Mục đích: Động cơ thực nghiệm Task 3 - Cross-Class Generalization, Concentric Geometry Telemetry
& Analytical Downstream Proxies (Table 3, Figure 2, Figure 3):
  1. Cross-Class Phantom Fabrication trên đủ 5 lớp an toàn giao thông:
     person (0), bicycle (1), car (2), motorcycle (3), bus (5).
  2. Object Size Breakdown chuẩn COCO (Small < 32^2, Medium 32^2..96^2, Large > 96^2).
  3. Concentric Multi-Scale Geometry Telemetry:
     - Xuất trực tiếp `pairwise_phantom_points` (center_distances, ious, iomins, area_ratios) cho Figure 2.
     - Đối chiếu tầng Encoder khởi tạo (S3/S4/S5) với diện tích box sau Decoder refine.
  4. Analytical Downstream Proxies (đã sửa bug cost matrix & bóc tách clear-corridor):
     - ByteTrack Hungarian Association Complexity & Phantom Hijack Rate.
     - AEB Pinhole Projection: tách bạch All-box vs Phantom-Only vs Clear-Corridor False Braking.
  5. Xuất tự động `outputs/raw_csv/stage3_downstream_per_image.csv` và `outputs/summary_json/table3_downstream_impact.json`.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from transformers import RTDetrForObjectDetection

from paper_2_phantom_fabrication.core.adv_cache import find_cache_file
from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    evaluate_coco_predictions,
    load_flexible_coco_cohort,
)
from paper_2_phantom_fabrication.core.hardware import detect_hardware
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.downstream.aeb_simulation import simulate_aeb_braking_events
from paper_2_phantom_fabrication.downstream.bytetrack_sim import simulate_bytetrack_tracking_failures
from paper_2_phantom_fabrication.experiments.config import (
    CROSS_CLASS_TARGETS,
    get_adv_cache_dir,
    get_img_size,
    get_model_name,
    get_model_tag,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
)
from paper_2_phantom_fabrication.experiments.engines.cache_engine import generate_single_attack_cache
from paper_2_phantom_fabrication.experiments.streaming_evaluator import (
    get_cohort_dataloader,
    run_streaming_condition_eval,
)
from paper_2_phantom_fabrication.utils.io_helpers import save_dicts_to_csv, save_json

logger = logging.getLogger("DownstreamEngine")


def run_stage_2_downstream_eval(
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
    seed: int = 42,
    random_start: bool = False,
    pgd_steps: int = 8,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Thực thi đánh giá chuyển giao liên lớp, hình học đồng tâm và proxy Downstream (Table 3)."""
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    for tmp_f in cdir.glob("tmp_*"):
        try:
            tmp_f.unlink()
        except Exception:
            pass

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
    logger.info(f"KHỞI CHẠY TASK 3: CROSS-CLASS, GEOMETRY & DOWNSTREAM PROXIES | Model={resolved_model} | N={n_samples}")
    logger.info("=" * 80)

    cohort = load_flexible_coco_cohort(
        img_folder, ann_file, n_samples=n_samples, seed=seed, img_size=img_size, preload_images=False
    )
    dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)
    n_eval = len(cohort["image_ids"])

    raw_model = load_detr_family_model(resolved_model, device=device)
    model = torch.nn.DataParallel(raw_model) if (hw_info.get("num_gpus", 0) > 1 and device.type == "cuda") else raw_model

    # 1. Cross-Class Phantom Fabrication trên đầy đủ 5 lớp an toàn giao thông
    cross_class_results: Dict[str, Any] = {}
    per_image_rows: List[Dict[str, Any]] = []

    for c_idx, c_name in CROSS_CLASS_TARGETS.items():
        logger.info(f"  [1/4 Cross-Class] Chế tạo Phantom DQF cho lớp: {c_name} (ID={c_idx})...")
        if not skip_cache_gen:
            cf = find_cache_file(
                attack="DQF", eps_num=16, steps=pgd_steps, target_class_idx=c_idx,
                n_eval=n_eval, cache_dir=cdir, model_tag=m_tag, pgd_seed=seed if random_start else None,
            )
            if cf is None or force_recompute:
                generate_single_attack_cache(
                    model=model, dataloader=dataloader, cohort=cohort, attack_name="DQF",
                    eps_int=16, steps=pgd_steps, target_class_idx=c_idx, cache_dir=cdir,
                    device=device, force_recompute=force_recompute, model_tag=m_tag,
                    random_start=random_start, pgd_seed=seed if random_start else None,
                )

        out_c = run_streaming_condition_eval(
            model=model, dataloader=dataloader, cohort=cohort, condition_type="DQF",
            target_class_idx=c_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
            attack_steps=pgd_steps, cache_dir=cdir, device=device, detector_backend="rtdetr",
            skip_cache_gen=skip_cache_gen, force_recompute=force_recompute, model_tag=m_tag,
            random_start=random_start, pgd_seed=seed if random_start else None,
        )
        matched_c = match_detections_against_gt(out_c["raw_detections"], cohort["gt_list"], iou_threshold=0.5, target_cls=c_idx)
        cross_class_results[c_name] = {
            "target_class_idx": int(c_idx),
            "target_class_name": c_name,
            "mAP50": round(float(out_c["metrics"]["mAP@50"]), 2),
            "fp_count": int(matched_c["total_fp"]),
            "tp_count": int(matched_c["total_tp"]),
            "phantoms": int(matched_c.get("total_phantoms", 0)),
            "phantoms_per_img": round(float(matched_c.get("total_phantoms", 0)) / max(n_eval, 1), 2),
            "asr_1_pct": round(float(matched_c.get("asr_1_pct", 0.0)), 2),
            "precision": round(float(matched_c["precision"]) * 100.0, 2),
            "recall": round(float(matched_c["recall"]) * 100.0, 2),
            "f1": round(float(matched_c["f1"]), 4),
        }
        for row in out_c["matched_stats"]:
            per_image_rows.append({
                "analysis": "cross_class",
                "condition": f"DQF_{c_name}",
                "target_class": c_idx,
                "image_id": row.get("image_id"),
                "tp": row.get("tp", 0),
                "fp": row.get("fp", 0),
                "phantoms": row.get("phantoms", 0),
                "is_asr_1": row.get("is_asr_1", 0),
            })

    # 2. Clean, EQF (kèm Concentric Geometry Telemetry + Displacement) & Untargeted PGD (cho ECDF Figure 2) & DQF
    logger.info("  [2/4 Geometry & Displacement] Đánh giá Clean, Untargeted_PGD, EQF (geometry) & DQF...")
    clean_out = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="Clean",
        target_class_idx=1, cache_dir=cdir, device=device, detector_backend="rtdetr",
        skip_cache_gen=skip_cache_gen, model_tag=m_tag,
    )
    clean_topk_ref = clean_out["clean_topk"]

    pgd_out = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="Untargeted_PGD",
        target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
        attack_steps=pgd_steps, clean_topk_reference=clean_topk_ref, cache_dir=cdir, device=device,
        detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
    )
    eqf_out = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="EQF",
        target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
        attack_steps=pgd_steps, clean_topk_reference=clean_topk_ref, cache_dir=cdir, device=device,
        detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
        compute_geometry=True,
    )
    dqf_out = run_streaming_condition_eval(
        model=model, dataloader=dataloader, cohort=cohort, condition_type="DQF",
        target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
        attack_steps=pgd_steps, clean_topk_reference=clean_topk_ref, cache_dir=cdir, device=device,
        detector_backend="rtdetr", skip_cache_gen=skip_cache_gen, force_recompute=force_recompute,
        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
        compute_geometry=True,
    )

    eqf_geom = eqf_out.get("geometry_telemetry", {})
    dqf_geom = dqf_out.get("geometry_telemetry", {})

    # 3. Analytical Downstream Proxies (ByteTrack + AEB phân tách Phantom-Only & Clear-Corridor)
    logger.info("  [3/4 Downstream Proxies] Mô phỏng ByteTrack Hungarian & AEB Pinhole Proxy...")
    aeb_sim = simulate_aeb_braking_events(
        clean_out["raw_detections"], dqf_out["raw_detections"], gt_list=cohort["gt_list"], target_cls=1
    )
    aeb_eqf_sim = simulate_aeb_braking_events(
        clean_out["raw_detections"], eqf_out["raw_detections"], gt_list=cohort["gt_list"], target_cls=1
    )
    aeb_sim["eqf_risk_28m"] = aeb_eqf_sim["adv_risk_28m"]
    aeb_sim["aeb_curve_eqf"] = aeb_eqf_sim["aeb_curve_adv"]
    if "adv_phantom_only_risk_28m" in aeb_eqf_sim:
        aeb_sim["eqf_phantom_only_risk_28m"] = aeb_eqf_sim["adv_phantom_only_risk_28m"]
        aeb_sim["eqf_clear_corridor_false_braking_rate_28m"] = aeb_eqf_sim["clear_corridor_false_braking_rate_28m"]

    bytetrack_sim = simulate_bytetrack_tracking_failures(
        clean_out["raw_detections"], dqf_out["raw_detections"], gt_list=cohort["gt_list"], target_cls=1, seed=seed
    )

    # 4. Size Breakdown chuẩn COCO (Small, Medium, Large)
    logger.info("  [4/4 Size Breakdown] Phân rã suy giảm mAP theo kích thước vật thể (Small / Medium / Large)...")
    size_bins = {
        "small": {"min_area": 0.0, "max_area": (32.0 / float(img_size)) ** 2},
        "medium": {"min_area": (32.0 / float(img_size)) ** 2, "max_area": (96.0 / float(img_size)) ** 2},
        "large": {"min_area": (96.0 / float(img_size)) ** 2, "max_area": 1e6},
    }
    size_breakdown: Dict[str, Any] = {}
    gt_list = cohort["gt_list"]

    for s_name, s_range in size_bins.items():
        sub_gt = []
        tot_objs = 0
        for i in range(len(gt_list)):
            gb = gt_list[i].get("boxes_xyxy", gt_list[i].get("boxes", np.zeros((0, 4), dtype=np.float32)))
            gl = np.asarray(gt_list[i].get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
            iscrowd = np.asarray(gt_list[i].get("iscrowd", np.zeros((len(gb),), dtype=bool)), dtype=bool)
            img_id = gt_list[i].get("image_id", i)
            if len(gb) > 0:
                areas = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
                m = (areas >= s_range["min_area"]) & (areas < s_range["max_area"])
                sub_gt.append({
                    "boxes_xyxy": gb[m],
                    "labels": gl[m],
                    "iscrowd": iscrowd[m] if len(iscrowd) == len(gb) else np.zeros((int(np.sum(m)),), dtype=bool),
                    "image_id": img_id,
                })
                tot_objs += int(np.sum(m))
            else:
                sub_gt.append({
                    "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                    "iscrowd": np.zeros((0,), dtype=bool),
                    "image_id": img_id,
                })

        if tot_objs > 0:
            c_eval = evaluate_coco_predictions(clean_out["raw_detections"], sub_gt)["mAP@50"]
            a_eval = evaluate_coco_predictions(dqf_out["raw_detections"], sub_gt)["mAP@50"]
            size_breakdown[s_name] = {
                "clean_mAP50": round(float(c_eval), 2),
                "dqf_mAP50": round(float(a_eval), 2),
                "drop_pp": round(float(a_eval - c_eval), 2),
                "drop_rel_pct": round(float((a_eval - c_eval) / max(c_eval, 1e-6) * 100.0), 1),
                "total_objects": tot_objs,
            }
        else:
            size_breakdown[s_name] = {
                "clean_mAP50": 0.0,
                "dqf_mAP50": 0.0,
                "drop_pp": 0.0,
                "drop_rel_pct": 0.0,
                "total_objects": 0,
                "note": "insufficient_objects_in_cohort",
            }

    downstream_and_figures = {
        "aeb_simulation": aeb_sim,
        "bytetrack_simulation": bytetrack_sim,
        "size_breakdown": size_breakdown,
        "pairwise_phantom_points": eqf_geom.get("pairwise_phantom_points", {}),
        "concentric_geometry_summary": {
            "EQF": eqf_geom.get("summary", {}),
            "DQF": dqf_geom.get("summary", {}),
        },
        "encoder_level_to_decoder_area": {
            "EQF": eqf_geom.get("encoder_level_to_decoder_area", {}),
            "DQF": dqf_geom.get("encoder_level_to_decoder_area", {}),
        },
        "level_pair_stratification": {
            "EQF": eqf_geom.get("level_pair_stratification", {}),
            "DQF": dqf_geom.get("level_pair_stratification", {}),
        },
        "untargeted_displacement_raw": pgd_out["displacement_rates_raw"],
        "eqf_displacement_raw": eqf_out["displacement_rates_raw"],
    }

    result_payload = {
        "metadata": {
            "model": resolved_model,
            "model_tag": m_tag,
            "n_images": n_eval,
            "cohort_seed": int(seed),
        },
        "cross_class": cross_class_results,
        "downstream_and_figures": downstream_and_figures,
    }

    raw_csv_dir = (Path(output_dir) / "raw_csv") if output_dir else get_raw_csv_dir()
    summary_dir = (Path(output_dir) / "summary_json") if output_dir else get_summary_json_dir()
    save_dicts_to_csv(per_image_rows, raw_csv_dir / "stage3_downstream_per_image.csv")
    save_json(result_payload, summary_dir / "table3_downstream_impact.json")

    return result_payload
