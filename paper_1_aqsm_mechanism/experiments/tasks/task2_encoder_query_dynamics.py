# -*- coding: utf-8 -*-
"""
Module: paper_1_aqsm_mechanism.experiments.tasks.task2_encoder_query_dynamics
Mục đích: Đánh giá thực nghiệm động lực học Encoder Memory & Query Selection trên toàn bộ tập ảnh COCO val2017:
  1. Phân rã độ biến đổi Multi-Scale Cosine Similarity qua các tầng S3 (80x80), S4 (40x40), S5 (20x20)
     và phân tầng không gian Foreground (vật thể) vs Background (nền) -> Phục vụ Table 5.
  2. Phân tích độ xáo trộn thứ hạng Top-K Query Selection: Overlap Top-300, Top-100, Top-50, Top-15,
     tỷ lệ trục xuất (evicted ratio), độ dịch chuyển trung vị (median rank shift), tương quan Spearman rho và Kendall tau -> Phục vụ Table 6.
  3. Kiểm chứng thực nghiệm giả thuyết Proposal Starvation (Object Coverage IoU >= 0.30, IoU >= 0.50, Center-in-GT).
  4. Đo phổ điểm tuyển chọn Proposal Score Spectrum (s^(1), s^(50), s^(300)), Dropoff margin và Query Logit distribution.

Đặc tính chuẩn công nghiệp (Production Standards):
  - Nhận tham số linh hoạt `--folder_image`, `--annotations`, `--output_dir`, `--cache_dir`, `--max_samples`.
  - Nạp ảnh theo lô lười (Lazy Batch Loading) chống tràn RAM khi chạy quy mô 5,000 ảnh.
  - Ghi nhận raw CSV từng ảnh và summary JSON đầy đủ ngữ cảnh phục vụ điền bài báo.
"""

import gc
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.adv_cache import load_cached_adv_images
from paper_1_aqsm_mechanism.core.coco_gt import compute_dataset_gt_union_null_baseline
from paper_1_aqsm_mechanism.core.dataset_loader import FlexibleCOCODataset
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.core.mechanism_analyzer import (
    analyze_encoder_memory_batch,
    analyze_query_selection_batch,
    extract_encoder_components,
)
from paper_1_aqsm_mechanism.experiments.audit_logger import ExperimentAuditLogger
from paper_1_aqsm_mechanism.experiments.config import (
    MODEL_NAME,
    RANDOM_SEED,
    configure_cpu_threads,
    detect_hardware_environment,
    get_device,
    get_epsilon_l_inf,
    get_img_size,
    get_pgd_num_steps,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
    update_experiment_paths,
)
from paper_1_aqsm_mechanism.utils.cli import create_base_parser
from paper_1_aqsm_mechanism.utils.io_helpers import save_json, write_csv_rows


def summarize_metric_list(arr: Sequence[float]) -> Dict[str, float]:
    """Tính toán bộ chỉ số thống kê mô tả (Mean, Std, SEM, Median, Min, Max, 95% CI)."""
    a = np.asarray(arr, dtype=np.float64)
    valid = a[~np.isnan(a)]
    if len(valid) == 0:
        return {"mean": float("nan"), "std": float("nan"), "sem": float("nan"), "median": float("nan"), "ci_95": [float("nan"), float("nan")]}
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    sem = float(std / np.sqrt(len(valid))) if len(valid) > 1 else 0.0
    med = float(np.median(valid))
    ci_low = float(np.percentile(valid, 2.5))
    ci_high = float(np.percentile(valid, 97.5))
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "sem": round(sem, 4),
        "median": round(med, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
    }


def run_encoder_query_dynamics_evaluation(
    wrapper: RTDETRModelWrapper,
    clean_imgs: Any,
    gt_list: List[Dict[str, Any]],
    image_ids: Sequence[int],
    attacks_to_eval: Sequence[str] = ("aqsm", "vanishing", "taskpgd"),
    batch_size: int = 10,
    cache_dir: Optional[Path] = None,
    audit_logger: Any = None,
    hf_labels: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Thực hiện phân tích toàn diện Encoder Memory & Query Selection Dynamics trên tập ảnh.
    Lưu trữ trực tiếp file CSV raw metrics và JSON summary Table 5, Table 6.
    """
    model = wrapper.model
    device = wrapper.device
    model.eval()

    n_total = len(gt_list)
    gt_boxes_batch = [gt.get("boxes_xyxy", np.zeros((0, 4), dtype=np.float32)) for gt in gt_list]
    n_q_model = int(getattr(wrapper, "num_queries", 300) or 300)
    eff_eps_num = int(round(get_epsilon_l_inf() * 255.0))
    eff_steps = get_pgd_num_steps()

    # Tính trước Null Baseline theo từng ảnh (Exact GT Union Area & Uniform Grid N_q Hit Rate)
    # để lưu đầy đủ dữ liệu ghép cặp (paired per-image) vào CSV cho kiểm định Paired TOST.
    print(f"\n>>> Đang tính toán phân phối thực nghiệm Null Baseline (GT Union & Uniform Grid {n_q_model})...")
    null_baseline_stats = compute_dataset_gt_union_null_baseline(
        gt_list,
        resolution=get_img_size(),
        num_queries=n_q_model,
    )
    per_img_union_pct = [float(v) * 100.0 for v in null_baseline_stats["per_image_union_areas"]]
    per_img_grid_pct = [float(v) * 100.0 for v in null_baseline_stats["per_image_uniform_grid_hits"]]

    results_by_attack: Dict[str, Any] = {}
    memory_results_by_attack: Dict[str, Any] = {}
    csv_rows = []

    for atk_name in attacks_to_eval:
        print("\n=======================================================")
        print(f"--> [Task 2] Phân tích cơ chế cho đòn: {atk_name.upper()} (N={n_total})...")
        print("=======================================================")

        adv_imgs, meta = load_cached_adv_images(
            attack=atk_name,
            eps_num=eff_eps_num,
            n_eval=n_total,
            clean_imgs=clean_imgs,
            expected_image_ids=image_ids,
            cache_dir=cache_dir,
            wrapper=wrapper,
            steps=eff_steps,
            hf_labels=hf_labels,
        )

        all_mem_records: List[Dict[str, Any]] = []
        all_query_records: List[Dict[str, Any]] = []

        n_batches = int(np.ceil(n_total / batch_size))
        for b_idx in tqdm(range(n_batches), desc=f"Dynamics {atk_name.upper()}"):
            start_i = b_idx * batch_size
            end_i = min(start_i + batch_size, n_total)

            b_clean = clean_imgs[start_i:end_i].to(device)
            b_adv = adv_imgs[start_i:end_i].to(device)
            b_gt = gt_boxes_batch[start_i:end_i]

            with torch.no_grad():
                c_comp = extract_encoder_components(model, b_clean)
                a_comp = extract_encoder_components(model, b_adv)

            mem_batch = analyze_encoder_memory_batch(c_comp, a_comp, b_gt)
            query_batch = analyze_query_selection_batch(c_comp, a_comp, b_gt)

            all_mem_records.extend(mem_batch)
            all_query_records.extend(query_batch)

        # 1. Tổng hợp Table 5: Encoder Memory Cosine Similarity & Relative L2
        s3_cos = [r["per_scale"]["S3"]["cosine"] for r in all_mem_records]
        s4_cos = [r["per_scale"]["S4"]["cosine"] for r in all_mem_records]
        s5_cos = [r["per_scale"]["S5"]["cosine"] for r in all_mem_records]
        fg_cos = [r["fg_cosine"] for r in all_mem_records]
        bg_cos = [r["bg_cosine"] for r in all_mem_records]
        all_cos = [r["all_cosine"] for r in all_mem_records]

        s3_l2 = [r["per_scale"]["S3"]["rel_l2"] for r in all_mem_records]
        s4_l2 = [r["per_scale"]["S4"]["rel_l2"] for r in all_mem_records]
        s5_l2 = [r["per_scale"]["S5"]["rel_l2"] for r in all_mem_records]
        fg_l2 = [r["fg_rel_l2"] for r in all_mem_records]
        bg_l2 = [r["bg_rel_l2"] for r in all_mem_records]
        all_l2 = [r["all_rel_l2"] for r in all_mem_records]

        memory_results_by_attack[atk_name] = {
            "cosine_similarity": {
                "S3": summarize_metric_list(s3_cos),
                "S4": summarize_metric_list(s4_cos),
                "S5": summarize_metric_list(s5_cos),
                "Foreground": summarize_metric_list(fg_cos),
                "Background": summarize_metric_list(bg_cos),
                "Overall": summarize_metric_list(all_cos),
            },
            "relative_l2_perturbation": {
                "S3": summarize_metric_list(s3_l2),
                "S4": summarize_metric_list(s4_l2),
                "S5": summarize_metric_list(s5_l2),
                "Foreground": summarize_metric_list(fg_l2),
                "Background": summarize_metric_list(bg_l2),
                "Overall": summarize_metric_list(all_l2),
            },
        }

        # 2. Tổng hợp Table 6: Query Selection Overlap, Eviction & Coverage
        top300_ov = [r["top300_overlap"] * 100.0 for r in all_query_records]
        top100_ov = [r["top100_overlap"] * 100.0 for r in all_query_records]
        top50_ov = [r["top50_overlap"] * 100.0 for r in all_query_records]
        evicted = [r["evicted_top15_ratio"] * 100.0 for r in all_query_records]
        rank_shift_top15 = [r["median_rank_shift_top15"] for r in all_query_records]
        rank_shift_fg = [r["median_rank_shift_fg_tokens"] for r in all_query_records]
        sp_rho = [r.get("spearman_all_proposals", r.get("spearman_2100", 0.0)) for r in all_query_records]
        kt_tau = [r.get("kendall_all_proposals", r.get("kendall_2100", 0.0)) for r in all_query_records]
        n_proposals_val = all_query_records[0].get("n_proposals", 8400) if all_query_records else 8400

        cov_center_c = [r["cov_center_clean"] * 100.0 for r in all_query_records]
        cov_center_a = [r["cov_center_adv"] * 100.0 for r in all_query_records]
        cov_iou50_c = [r["cov_iou50_clean"] * 100.0 for r in all_query_records]
        cov_iou50_a = [r["cov_iou50_adv"] * 100.0 for r in all_query_records]
        cov_iou30_c = [r["cov_iou30_clean"] * 100.0 for r in all_query_records]
        cov_iou30_a = [r["cov_iou30_adv"] * 100.0 for r in all_query_records]

        # 2b. Đường cong phổ điểm thực nghiệm 300 hạng (thay thế hoàn toàn nội suy 3 điểm)
        clean_curves = np.stack([np.asarray(r["clean_top_nq_curve"], dtype=np.float64) for r in all_query_records], axis=0)
        adv_curves = np.stack([np.asarray(r["adv_top_nq_curve"], dtype=np.float64) for r in all_query_records], axis=0)
        ddof_curve = 1 if len(all_query_records) > 1 else 0
        sqrt_n_curve = np.sqrt(max(1, len(all_query_records)))
        clean_rank_curve_mean = np.round(np.mean(clean_curves, axis=0), 6).tolist()
        clean_rank_curve_sem = np.round(np.std(clean_curves, axis=0, ddof=ddof_curve) / sqrt_n_curve, 6).tolist()
        adv_rank_curve_mean = np.round(np.mean(adv_curves, axis=0), 6).tolist()
        adv_rank_curve_sem = np.round(np.std(adv_curves, axis=0, ddof=ddof_curve) / sqrt_n_curve, 6).tolist()

        results_by_attack[atk_name] = {
            "n_proposals": n_proposals_val,
            "top300_overlap_pct": summarize_metric_list(top300_ov),
            "top100_overlap_pct": summarize_metric_list(top100_ov),
            "top50_overlap_pct": summarize_metric_list(top50_ov),
            "evicted_top15_fg_pct": summarize_metric_list(evicted),
            "weighted_turnover": {
                "unweighted_turnover_pct": summarize_metric_list([r["unweighted_turnover_pct"] for r in all_query_records]),
                "conf_weighted_turnover_pct": summarize_metric_list([r["conf_weighted_turnover_pct"] for r in all_query_records]),
                "dcg_rank_weighted_turnover_pct": summarize_metric_list([r["dcg_rank_weighted_turnover_pct"] for r in all_query_records]),
                "top25_evicted_from_nq_pct": summarize_metric_list([r["top25_evicted_from_nq_pct"] for r in all_query_records]),
                "top50_evicted_from_nq_pct": summarize_metric_list([r["top50_evicted_from_nq_pct"] for r in all_query_records]),
                "top100_evicted_from_nq_pct": summarize_metric_list([r["top100_evicted_from_nq_pct"] for r in all_query_records]),
            },
            "median_rank_shift_top15": summarize_metric_list(rank_shift_top15),
            "median_rank_shift_fg_tokens": summarize_metric_list(rank_shift_fg),
            "spearman_rho_all_proposals": summarize_metric_list(sp_rho),
            "kendall_tau_all_proposals": summarize_metric_list(kt_tau),
            # Backward compatibility aliases
            "spearman_rho_2100": summarize_metric_list(sp_rho),
            "kendall_tau_2100": summarize_metric_list(kt_tau),
            "object_coverage": {
                "center_in_gt_clean_pct": summarize_metric_list(cov_center_c),
                "center_in_gt_adv_pct": summarize_metric_list(cov_center_a),
                "gt_object_coverage_center_clean_pct": summarize_metric_list(cov_center_c),
                "gt_object_coverage_center_adv_pct": summarize_metric_list(cov_center_a),
                "iou50_clean_pct": summarize_metric_list(cov_iou50_c),
                "iou50_adv_pct": summarize_metric_list(cov_iou50_a),
                "iou30_clean_pct": summarize_metric_list(cov_iou30_c),
                "iou30_adv_pct": summarize_metric_list(cov_iou30_a),
            },
            "anchor_foreground_ratio": {
                "clean_top300_fg_ratio_pct": summarize_metric_list([r.get("anchor_foreground_ratio_clean", r.get("fg_query_ratio_clean_top300", 0.0)) * 100.0 for r in all_query_records]),
                "adv_top300_fg_ratio_pct": summarize_metric_list([r.get("anchor_foreground_ratio_adv", r.get("fg_query_ratio_adv_top300", 0.0)) * 100.0 for r in all_query_records]),
            },
            "spatial_clustering": {
                "clean_annd": summarize_metric_list([r["clean_annd"] for r in all_query_records if "clean_annd" in r]),
                "adv_annd": summarize_metric_list([r["adv_annd"] for r in all_query_records if "adv_annd" in r]),
                "clean_spatial_variance": summarize_metric_list([r["clean_spatial_variance"] for r in all_query_records if "clean_spatial_variance" in r]),
                "adv_spatial_variance": summarize_metric_list([r["adv_spatial_variance"] for r in all_query_records if "adv_spatial_variance" in r]),
            },
            "score_spectrum": {
                "clean_s1": summarize_metric_list([r["clean_s1"] for r in all_query_records]),
                "clean_s50": summarize_metric_list([r["clean_s50"] for r in all_query_records]),
                "clean_s300": summarize_metric_list([r["clean_s300"] for r in all_query_records]),
                "clean_dropoff": summarize_metric_list([r["clean_dropoff"] for r in all_query_records]),
                "clean_margin": summarize_metric_list([r["clean_enc_margin"] for r in all_query_records]),
                "adv_s1": summarize_metric_list([r["adv_s1"] for r in all_query_records]),
                "adv_s50": summarize_metric_list([r["adv_s50"] for r in all_query_records]),
                "adv_s300": summarize_metric_list([r["adv_s300"] for r in all_query_records]),
                "adv_dropoff": summarize_metric_list([r["adv_dropoff"] for r in all_query_records]),
                "adv_margin": summarize_metric_list([r["adv_enc_margin"] for r in all_query_records]),
                "clean_boundary_step_gap": summarize_metric_list([r["clean_boundary_step_gap"] for r in all_query_records]),
                "adv_boundary_step_gap": summarize_metric_list([r["adv_boundary_step_gap"] for r in all_query_records]),
                "clean_top_to_cutoff_span": summarize_metric_list([r["clean_top_to_cutoff_span"] for r in all_query_records]),
                "adv_top_to_cutoff_span": summarize_metric_list([r["adv_top_to_cutoff_span"] for r in all_query_records]),
                "clean_rank_curve_mean": clean_rank_curve_mean,
                "clean_rank_curve_sem": clean_rank_curve_sem,
                "adv_rank_curve_mean": adv_rank_curve_mean,
                "adv_rank_curve_sem": adv_rank_curve_sem,
            },
        }

        for i in range(n_total):
            m_r = all_mem_records[i]
            q_r = all_query_records[i]
            fg_clean_pct = q_r.get("anchor_foreground_ratio_clean", q_r.get("fg_query_ratio_clean_top300", 0.0)) * 100.0
            fg_adv_pct = q_r.get("anchor_foreground_ratio_adv", q_r.get("fg_query_ratio_adv_top300", 0.0)) * 100.0
            csv_rows.append([
                atk_name,
                i,
                image_ids[i],
                m_r["per_scale"]["S3"]["cosine"],
                m_r["per_scale"]["S4"]["cosine"],
                m_r["per_scale"]["S5"]["cosine"],
                m_r["fg_cosine"],
                m_r["bg_cosine"],
                m_r["all_cosine"],
                q_r["top300_overlap"],
                q_r["top100_overlap"],
                q_r["top50_overlap"],
                q_r["evicted_top15_ratio"],
                round(q_r["conf_weighted_turnover_pct"], 4),
                round(q_r["dcg_rank_weighted_turnover_pct"], 4),
                round(q_r["top25_evicted_from_nq_pct"], 4),
                q_r["median_rank_shift_top15"],
                q_r.get("spearman_all_proposals", q_r.get("spearman_2100", 0.0)),
                q_r.get("kendall_all_proposals", q_r.get("kendall_2100", 0.0)),
                q_r.get("spearman_2100", 0.0),
                q_r.get("kendall_2100", 0.0),
                q_r["cov_center_clean"],
                q_r["cov_center_adv"],
                q_r["cov_iou50_clean"],
                q_r["cov_iou50_adv"],
                q_r["clean_dropoff"],
                q_r["adv_dropoff"],
                round(fg_clean_pct, 4),
                round(fg_adv_pct, 4),
                round(per_img_union_pct[i], 4),
                round(per_img_grid_pct[i], 4),
            ])

        del adv_imgs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    raw_csv_path = get_raw_csv_dir() / "encoder_query_dynamics_raw.csv"
    headers = [
        "attack", "image_index", "image_id",
        "cos_s3", "cos_s4", "cos_s5", "cos_fg", "cos_bg", "cos_all",
        "top300_overlap", "top100_overlap", "top50_overlap", "evicted_top15",
        "conf_weighted_turnover_pct", "dcg_rank_weighted_turnover_pct", "top25_evicted_from_nq_pct",
        "rank_shift_top15", "spearman_all_proposals", "kendall_all_proposals", "spearman_2100", "kendall_2100",
        "cov_center_clean", "cov_center_adv", "cov_iou50_clean", "cov_iou50_adv",
        "clean_dropoff", "adv_dropoff",
        "anchor_fg_ratio_clean_pct", "anchor_fg_ratio_adv_pct", "gt_union_null_pct", "uniform_grid_300_hit_pct",
    ]
    write_csv_rows(raw_csv_path, headers, csv_rows)
    print(f"\n>>> Đã ghi nhận số liệu thô per-image: {raw_csv_path}")

    summary_json_dir = get_summary_json_dir()
    summary_json_dir.mkdir(parents=True, exist_ok=True)
    active_model_name = getattr(wrapper, "pretrained_model_name", None) or resolve_model_name()

    json_path_mem = summary_json_dir / "encoder_memory_analysis.json"
    mem_payload = {
        "experiment": "Table 5: Multi-Scale Encoder Memory Deformation",
        "n_images": n_total,
        "model": active_model_name,
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": memory_results_by_attack,
    }
    save_json(mem_payload, json_path_mem)
    print(f">>> Đã xuất JSON Table 5: {json_path_mem}")

    json_path_query = summary_json_dir / "query_selection_dynamics.json"
    query_payload = {
        "experiment": "Table 6: Query Selection Perturbation Dynamics",
        "n_images": n_total,
        "model": active_model_name,
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "empirical_null_baseline": null_baseline_stats,
        "results": results_by_attack,
    }
    save_json(query_payload, json_path_query)
    save_json(query_payload, summary_json_dir / "encoder_query_dynamics.json")
    print(f">>> Đã xuất JSON Table 6: {json_path_query}")

    return {
        "table5_memory": memory_results_by_attack,
        "table6_query_selection": results_by_attack,
    }


def main():
    parser = create_base_parser("Encoder Memory & Query Selection Dynamics", task_name="Task 2")
    parser.add_argument("--attacks", type=str, default="aqsm,vanishing,taskpgd", help="Danh sách đòn tấn công")
    args = parser.parse_args()

    chosen_model = resolve_model_name(getattr(args, "model", None))
    update_experiment_paths(
        folder_image=args.folder_image,
        annotations=args.annotations,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        model=chosen_model,
    )

    configure_cpu_threads(args.threads)
    hw_info = detect_hardware_environment(preferred_device=args.device)
    device = get_device(preferred=args.device)
    batch_size = args.batch_size if args.batch_size is not None else hw_info["recommended_batch_size"]

    audit_logger = ExperimentAuditLogger(task_name="task2_encoder_query_dynamics")

    # Nạp mô hình RT-DETR
    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()
    model = wrapper.model

    # Nạp dataset linh hoạt hỗ trợ max_samples
    dataset = FlexibleCOCODataset(
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        img_size=get_img_size(),
        id2label=model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=args.max_samples,
    )

    clean_imgs = dataset.tensors
    gt_list = dataset.gt_list
    image_ids = dataset.image_ids
    n_total = len(dataset)

    audit_logger.log_metadata({
        "folder_image": str(args.folder_image),
        "total_images": n_total,
        "batch_size": batch_size,
        "threads": args.threads,
        "device": str(device),
        "hardware_info": hw_info,
        "attacks": args.attacks,
        "random_seed": RANDOM_SEED,
        "model_name": chosen_model,
        "max_samples": args.max_samples,
    })

    attacks_to_eval = [a.strip().lower() for a in args.attacks.split(",") if a.strip()]

    run_encoder_query_dynamics_evaluation(
        wrapper=wrapper,
        clean_imgs=clean_imgs,
        gt_list=gt_list,
        image_ids=image_ids,
        attacks_to_eval=attacks_to_eval,
        batch_size=batch_size,
        cache_dir=Path(args.cache_dir),
        audit_logger=audit_logger,
        hf_labels=dataset.hf_labels,
    )

    audit_logger.close()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("\n[HOÀN THÀNH TOÀN BỘ] Task 2: Encoder Memory & Query Selection Dynamics thành công!")


if __name__ == "__main__":
    main()
