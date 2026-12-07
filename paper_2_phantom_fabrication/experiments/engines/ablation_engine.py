# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.engines.ablation_engine
Mục đích: Động cơ thực nghiệm Task 2 - Sensitivity Sweeps & Dose-Response Ablation (Table 2):
  1. Perturbation Budget Sweep: eps in {2, 4, 8, 12, 16}/255 (T=8 cố định).
  2. Optimization Iteration Sweep: T in {2, 4, 8, 15, 30} (eps=16/255 cố định).
  3. Dose-Response Sweep: K_bg in {5, 10, 25, 50, 100, 200} so sánh EQF vs EQF_Preserve.

Đã khắc phục triệt để 2 bug khoa học nghiêm trọng ở phiên bản cũ:
  - BUG 1: Chạy Clean pass trước để lấy `clean_topk_reference` -> đo chính xác `displacement_rate`
           cho toàn bộ budget sweep, iteration sweep và dose-response sweep.
  - BUG 2: Truyền `k_fake_eqf=k_val` kèm cache key độc lập & `force_recompute=True` khi quét K_bg
           để tuyệt đối không bao giờ nạp nhầm cache K_bg=50 cho các mức K_bg khác!
  - Xuất tự động `outputs/raw_csv/stage2_sensitivity_per_image.csv` và `outputs/summary_json/table2_sensitivity_sweeps.json`.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import RTDetrForObjectDetection

from paper_2_phantom_fabrication.core.adv_cache import find_cache_file
from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    load_flexible_coco_cohort,
)
from paper_2_phantom_fabrication.core.hardware import detect_hardware
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.experiments.config import (
    BUDGET_SWEEP_EPSILONS,
    DOSE_RESPONSE_K_BG,
    ITERATION_SWEEP_STEPS,
    get_adv_cache_dir,
    get_img_size,
    get_model_name,
    get_model_tag,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
    resolve_pgd_schedule,
)
from paper_2_phantom_fabrication.experiments.engines.cache_engine import generate_single_attack_cache
from paper_2_phantom_fabrication.experiments.streaming_evaluator import (
    get_cohort_dataloader,
    run_streaming_condition_eval,
)
from paper_2_phantom_fabrication.utils.io_helpers import save_dicts_to_csv, save_json

logger = logging.getLogger("AblationEngine")


def run_stage_2_sensitivity_sweeps(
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
    random_start: bool = False,
    seed: int = 42,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Thực thi quét độ nhạy ngân sách nhiễu, số bước lặp PGD và đường cong Dose-Response (Table 2)."""
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    for tmp_f in cdir.glob("tmp_*"):
        try:
            tmp_f.unlink()
        except Exception:
            pass

    disk_free_gb = shutil.disk_usage(cdir).free / (1024 ** 3)
    if disk_free_gb < 3.5:
        logger.warning(
            f"[DISK SAFE] Dung lượng đĩa trống ({disk_free_gb:.2f} GB < 3.5 GB) -> "
            f"chuyển Task 2 sang On-The-Fly GPU VRAM streaming (0 GB đĩa)."
        )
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
    logger.info(f"KHỞI CHẠY TASK 2: SENSITIVITY SWEEPS & DOSE-RESPONSE | Model={resolved_model} | N={n_samples}")
    logger.info("=" * 80)

    cohort = load_flexible_coco_cohort(
        img_folder, ann_file, n_samples=n_samples, seed=seed, img_size=img_size, preload_images=False
    )
    dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)
    n_eval = len(cohort["image_ids"])

    raw_model = load_detr_family_model(resolved_model, device=device)
    model = torch.nn.DataParallel(raw_model) if (hw_info.get("num_gpus", 0) > 1 and device.type == "cuda") else raw_model

    # 0. Clean reference pass để đo chính xác displacement_rate và clean baseline mAP50
    logger.info("  [0/3] Đánh giá Clean baseline lấy clean_topk_reference cho tính displacement_rate...")
    clean_out = run_streaming_condition_eval(
        model=model,
        dataloader=dataloader,
        cohort=cohort,
        condition="Clean",
        target_class_idx=target_class_idx,
        device=device,
        model_tag=m_tag,
    )
    clean_topk_ref = clean_out["clean_topk"]

    budget_sweep_results: Dict[str, Any] = {}
    iteration_sweep_results: Dict[str, Any] = {}
    dose_response_sweep_results: Dict[str, Any] = {}
    per_image_rows: List[Dict[str, Any]] = []

    def _record_per_image(sweep_name: str, param_label: str, atk: str, eval_out: Dict[str, Any]) -> None:
        for row in eval_out["matched_stats"]:
            per_image_rows.append({
                "sweep": sweep_name,
                "param": param_label,
                "attack": atk,
                "model": m_tag,
                "image_id": row.get("image_id"),
                "tp": row.get("tp", 0),
                "fp": row.get("fp", 0),
                "phantoms": row.get("phantoms", 0),
                "precision": round(float(row.get("precision", 0.0)), 4),
                "recall": round(float(row.get("recall", 0.0)), 4),
                "is_asr_1": row.get("is_asr_1", 0),
                "is_asr_3": row.get("is_asr_3", 0),
                "displacement_rate": row.get("displacement_rate", 0.0),
            })

    # 1. Perturbation Budget Sweep: eps in {2, 4, 8, 12, 16} / 255
    for eps_val in BUDGET_SWEEP_EPSILONS:
        eps_f = float(eps_val) / 255.0
        eff_steps, alpha_f = resolve_pgd_schedule(eps_f, base_steps=8)
        budget_sweep_results[f"eps_{eps_val}"] = {}

        for atk in ("EQF", "DQF"):
            logger.info(f"  [1/3 Budget Sweep] {atk} | eps={eps_val}/255 | steps={eff_steps} | alpha={alpha_f:.5f}")
            if not skip_cache_gen:
                cf = find_cache_file(
                    attack=atk, eps_num=eps_val, steps=eff_steps, target_class_idx=target_class_idx,
                    n_eval=n_eval, cache_dir=cdir, model_tag=m_tag, pgd_seed=seed if random_start else None,
                )
                if cf is None or force_recompute:
                    generate_single_attack_cache(
                        model=model, dataloader=dataloader, cohort=cohort, attack_name=atk,
                        eps_int=eps_val, steps=eff_steps, target_class_idx=target_class_idx,
                        cache_dir=cdir, device=device, force_recompute=force_recompute,
                        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
                    )

            out = run_streaming_condition_eval(
                model=model, dataloader=dataloader, cohort=cohort, condition_type=atk,
                target_class_idx=target_class_idx, attack_eps=eps_f, attack_alpha=alpha_f,
                attack_steps=eff_steps, clean_topk_reference=clean_topk_ref, cache_dir=cdir,
                device=device, detector_backend="rtdetr", skip_cache_gen=skip_cache_gen,
                force_recompute=force_recompute, model_tag=m_tag, random_start=random_start,
                pgd_seed=seed if random_start else None,
            )
            matched = match_detections_against_gt(out["raw_detections"], cohort["gt_list"], iou_threshold=0.5, target_cls=target_class_idx)
            n_imgs_eff = max(n_eval, 1)
            budget_sweep_results[f"eps_{eps_val}"][atk] = {
                "mAP50": round(out["metrics"]["mAP@50"], 2),
                "mAP75": round(out["metrics"]["mAP@75"], 2),
                "fp_count": int(matched["total_fp"]),
                "tp_count": int(matched["total_tp"]),
                "phantoms": int(matched.get("total_phantoms", 0)),
                "phantoms_per_img": round(float(matched.get("total_phantoms", 0)) / n_imgs_eff, 2),
                "recall_pct": round(float(out["recall_mean"]), 2),
                "displacement_rate": round(float(out["displacement_rate_mean"]), 2),
                "asr_pct": round(float(matched.get("asr_pct", 0.0)), 2),
                "asr_1_pct": round(float(matched.get("asr_1_pct", 0.0)), 2),
                "asr_3_pct": round(float(matched.get("asr_3_pct", 0.0)), 2),
                "f1": round(float(matched["f1"]), 4),
            }
            _record_per_image("budget", f"eps_{eps_val}", atk, out)

    # 2. Optimization Iteration Sweep: T in {2, 4, 8, 15, 30}
    for st in ITERATION_SWEEP_STEPS:
        iteration_sweep_results[f"steps_{st}"] = {}
        for atk in ("EQF", "DQF"):
            logger.info(f"  [2/3 Steps Sweep] {atk} | steps={st} | eps=16/255")
            if not skip_cache_gen:
                cf = find_cache_file(
                    attack=atk, eps_num=16, steps=st, target_class_idx=target_class_idx,
                    n_eval=n_eval, cache_dir=cdir, model_tag=m_tag, pgd_seed=seed if random_start else None,
                )
                if cf is None or force_recompute:
                    generate_single_attack_cache(
                        model=model, dataloader=dataloader, cohort=cohort, attack_name=atk,
                        eps_int=16, steps=st, target_class_idx=target_class_idx,
                        cache_dir=cdir, device=device, force_recompute=force_recompute,
                        model_tag=m_tag, random_start=random_start, pgd_seed=seed if random_start else None,
                    )

            out = run_streaming_condition_eval(
                model=model, dataloader=dataloader, cohort=cohort, condition_type=atk,
                target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
                attack_steps=st, clean_topk_reference=clean_topk_ref, cache_dir=cdir,
                device=device, detector_backend="rtdetr", skip_cache_gen=skip_cache_gen,
                force_recompute=force_recompute, model_tag=m_tag, random_start=random_start,
                pgd_seed=seed if random_start else None,
            )
            matched = match_detections_against_gt(out["raw_detections"], cohort["gt_list"], iou_threshold=0.5, target_cls=target_class_idx)
            n_imgs_eff = max(n_eval, 1)
            iteration_sweep_results[f"steps_{st}"][atk] = {
                "mAP50": round(out["metrics"]["mAP@50"], 2),
                "mAP75": round(out["metrics"]["mAP@75"], 2),
                "fp_count": int(matched["total_fp"]),
                "tp_count": int(matched["total_tp"]),
                "phantoms": int(matched.get("total_phantoms", 0)),
                "phantoms_per_img": round(float(matched.get("total_phantoms", 0)) / n_imgs_eff, 2),
                "recall_pct": round(float(out["recall_mean"]), 2),
                "displacement_rate": round(float(out["displacement_rate_mean"]), 2),
                "asr_pct": round(float(matched.get("asr_pct", 0.0)), 2),
                "asr_1_pct": round(float(matched.get("asr_1_pct", 0.0)), 2),
                "asr_3_pct": round(float(matched.get("asr_3_pct", 0.0)), 2),
                "f1": round(float(matched["f1"]), 4),
            }
            _record_per_image("iteration", f"steps_{st}", atk, out)

    # 3. Dose-Response Sweep: K_bg in {5, 10, 25, 50, 100, 200} (EQF vs EQF_Preserve)
    # Bắt buộc force_recompute=True để tuyệt đối không nạp nhầm cache giữa các mức K_bg
    for k_val in DOSE_RESPONSE_K_BG:
        dose_response_sweep_results[f"k_{k_val}"] = {}
        for atk in ("EQF", "EQF_Preserve"):
            logger.info(f"  [3/3 Dose-Response] {atk} | K_bg={k_val} (On-The-Fly, clean_topk_ref enabled)")
            out = run_streaming_condition_eval(
                model=model, dataloader=dataloader, cohort=cohort, condition_type=atk,
                target_class_idx=target_class_idx, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0,
                attack_steps=8, clean_topk_reference=clean_topk_ref, cache_dir=cdir,
                device=device, detector_backend="rtdetr", skip_cache_gen=True,
                force_recompute=True, model_tag=m_tag, k_fake_eqf=int(k_val),
                random_start=random_start, pgd_seed=seed if random_start else None,
            )
            matched = match_detections_against_gt(out["raw_detections"], cohort["gt_list"], iou_threshold=0.5, target_cls=target_class_idx)
            n_imgs_eff = max(n_eval, 1)
            dose_response_sweep_results[f"k_{k_val}"][atk] = {
                "k_bg": int(k_val),
                "mAP50": round(out["metrics"]["mAP@50"], 2),
                "fp_count": int(matched["total_fp"]),
                "tp_count": int(matched["total_tp"]),
                "phantoms": int(matched.get("total_phantoms", 0)),
                "phantoms_per_img": round(float(matched.get("total_phantoms", 0)) / n_imgs_eff, 2),
                "recall_pct": round(float(out["recall_mean"]), 2),
                "displacement_rate": round(float(out["displacement_rate_mean"]), 2),
                "asr_1_pct": round(float(matched.get("asr_1_pct", 0.0)), 2),
                "asr_3_pct": round(float(matched.get("asr_3_pct", 0.0)), 2),
            }
            _record_per_image("dose_response", f"k_{k_val}", atk, out)

    result_payload: Dict[str, Any] = {
        "metadata": {
            "model": resolved_model,
            "model_tag": m_tag,
            "n_images": n_eval,
            "cohort_seed": int(seed),
            "target_class_idx": int(target_class_idx),
            "clean_mAP50_operational": round(float(clean_out["mAP50_operational"]), 2),
            "clean_recall_pct": round(float(clean_out["recall_mean"]), 2),
        },
        "budget_sweep": budget_sweep_results,
        "iteration_sweep": iteration_sweep_results,
        "dose_response_sweep": dose_response_sweep_results,
    }

    raw_csv_dir = (Path(output_dir) / "raw_csv") if output_dir else get_raw_csv_dir()
    summary_dir = (Path(output_dir) / "summary_json") if output_dir else get_summary_json_dir()
    save_dicts_to_csv(per_image_rows, raw_csv_dir / "stage2_sensitivity_per_image.csv")
    save_json(result_payload, summary_dir / "table2_sensitivity_sweeps.json")

    return result_payload
