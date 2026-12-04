# -*- coding: utf-8 -*-
"""
Task 10: Thực nghiệm kiểm chứng bổ sung phản hồi phản biện (Paper 1 - RT-DETR AQSM)
Chạy trên GPU (Vast.ai RTX 4090) cho cả RT-DETR-R18VD và RT-DETR-R50VD với giao thức
đồng bộ 100% với `task5_matched_sweep.py`:
  1. Image-Grouped 5-Fold Cross-Validation (GroupKFold theo `image_index`) cho hồi quy
     chẩn đoán 2 tầng cấp từng ảnh (Encoder + Decoder), đối chiếu trực tiếp với pair-level
     5-Fold CV trên cùng dữ liệu (báo cáo cả 7 họ hoạt động lẫn 8 họ gồm stationary null).
  2. Quét 6 ngân sách eps in {0.5, 1, 2, 4, 8, 16}/255 (N=500, T=20) cho biến thể mạnh hơn
     của AQSM (`aqsm_suppr_only`: chỉ L_suppr, lambda_rank=0, lambda_elev=0) để kiểm chứng
     xem hiện tượng đảo thứ tự với Query Vanishing và End-to-End PGD có còn giữ nguyên hay không.
  3. Kiểm chứng khởi tạo PGD (`zero-start` vs `random-start` U[-eps, eps]) cho đối chứng
     `pure_memory` (Memory-Disruption Control) ở eps=16/255, T=15 (N=500), kèm đo thực tế
     biên độ gradient tại bước t=0 trên RT-DETR (giải thích cơ chế FP32 cosine + sign()).
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.attack_generator import DETRAttackGenerator
from paper_1_aqsm_mechanism.core.coco_gt import (
    compute_per_image_coco_aps,
    evaluate_coco_predictions,
    postprocess_rtdetr_predictions,
)
from paper_1_aqsm_mechanism.core.dataset_loader import FlexibleCOCODataset
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.core.mechanism_analyzer import (
    compute_weighted_selection_turnover,
    extract_encoder_components,
)
from paper_1_aqsm_mechanism.experiments.config import (
    RANDOM_SEED,
    get_img_size,
    resolve_model_name,
    resolve_pgd_schedule,
)
from paper_1_aqsm_mechanism.experiments.tasks.task5_matched_sweep import (
    _dispatch_attack_batch,
    _flatten_post_encoder_hidden,
    fit_ols_with_cv,
)


def _generate_pure_memory_with_init(
    attacker: DETRAttackGenerator,
    images: torch.Tensor,
    steps: int,
    alpha: float,
    random_start: bool,
    image_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Sinh nhiễu Memory-Disruption hỗ trợ zero-start và random-start U[-eps, eps], đo gradient tại t=0."""
    model = attacker.model
    model.eval()
    orig = images.clone().detach().to(attacker.device)

    with torch.no_grad():
        clean_out = model(pixel_values=orig, return_dict=True)
        clean_enc_hidden = [h.detach() for h in clean_out.encoder_last_hidden_state]

    adv_images = attacker._init_pgd_start(
        orig,
        random_start=random_start,
        restart_idx=0,
        base_seed=42,
        image_ids=image_ids,
    )

    step0_stats: Dict[str, float] = {"max_abs_grad": 0.0, "nonzero_grad_frac": 0.0, "mean_cos_t0": 1.0}
    for t in range(steps):
        adv_images.requires_grad_(True)
        outputs = model(pixel_values=adv_images, return_dict=True)
        loss_mem = torch.zeros((), device=attacker.device)
        cos_vals: List[float] = []
        for h_adv, h_cln in zip(outputs.encoder_last_hidden_state, clean_enc_hidden):
            c_val = attacker._token_cosine_similarity(h_adv, h_cln).mean()
            loss_mem = loss_mem + c_val
            cos_vals.append(float(c_val.item()))

        model.zero_grad()
        if adv_images.grad is not None:
            adv_images.grad.zero_()
        loss_mem.backward()

        with torch.no_grad():
            g = adv_images.grad
            if t == 0 and g is not None:
                step0_stats = {
                    "max_abs_grad": float(g.abs().max().item()),
                    "nonzero_grad_frac": float((g != 0).float().mean().item()),
                    "mean_cos_t0": float(np.mean(cos_vals)),
                }
            grad_sign = g.sign() if g is not None else torch.zeros_like(adv_images)
            adv_images = adv_images - alpha * grad_sign
            delta = torch.clamp(adv_images - orig, min=-attacker.epsilon, max=attacker.epsilon)
            adv_images = torch.clamp(orig + delta, min=0.0, max=1.0).detach()

    return adv_images, step0_stats


def _eval_batch_metrics(
    model: Any,
    c_sub: torch.Tensor,
    a_sub: torch.Tensor,
    clean_topk_ind: List[np.ndarray],
    clean_enc_scores: List[np.ndarray],
    clean_top15_idx: List[np.ndarray],
    clean_dec_top10_conf: List[float],
    clean_dec_top10_boxes: List[np.ndarray],
    start: int,
    pp_mode: str,
    is_sigmoid: bool,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, float]]]:
    """Đánh giá đồng bộ các chỉ số encoder/decoder khớp 100% công thức trong task5_matched_sweep.py."""
    preds: List[Dict[str, np.ndarray]] = []
    per_img_rows: List[Dict[str, float]] = []
    with torch.no_grad():
        out = model(a_sub)
        preds.extend(postprocess_rtdetr_predictions(out.logits, out.pred_boxes, mode=pp_mode, max_dets=100))

        a_dec_probs = torch.sigmoid(out.logits) if is_sigmoid else torch.softmax(out.logits, dim=-1)[..., :-1]
        a_dec_max_p, _ = a_dec_probs.max(dim=-1)
        k_dec = min(10, a_dec_max_p.shape[1])
        m_cand = min(30, a_dec_max_p.shape[1])
        a_top10_p = torch.topk(a_dec_max_p, k=k_dec, dim=-1).values.mean(dim=-1).cpu().numpy()
        a_topm_idx = torch.topk(a_dec_max_p, k=m_cand, dim=-1).indices
        a_topm_boxes = torch.gather(out.pred_boxes, 1, a_topm_idx.unsqueeze(-1).expand(-1, -1, 4)).cpu().numpy()

        c_comp = extract_encoder_components(model, c_sub)
        a_comp = extract_encoder_components(model, a_sub)
        a_ind = a_comp["topk_ind"].cpu().numpy()

        c_post = _flatten_post_encoder_hidden(c_comp.get("encoder_last_hidden_state"))
        a_post = _flatten_post_encoder_hidden(a_comp.get("encoder_last_hidden_state"))
        if c_post is not None and a_post is not None:
            post_cos_b = F.cosine_similarity(c_post, a_post, dim=-1).mean(dim=-1).cpu().numpy()
        else:
            post_cos_b = F.cosine_similarity(c_comp["source_flatten"], a_comp["source_flatten"], dim=-1).mean(dim=-1).cpu().numpy()

        bsz = a_sub.shape[0]
        for b in range(bsz):
            gi = start + b
            ic_b = clean_topk_ind[gi]
            sc_b = clean_enc_scores[gi]
            ia_b = a_ind[b]

            w_turn = compute_weighted_selection_turnover(sc_b, ic_b, ia_b)
            unw_turn = float(w_turn["unweighted_turnover_pct"])
            dcg_turn = float(w_turn["dcg_rank_weighted_turnover_pct"])
            evict15 = float(np.mean(~np.isin(clean_top15_idx[gi], ia_b))) * 100.0
            post_cos = float(post_cos_b[b])

            dec_conf_drop = float(clean_dec_top10_conf[gi] - a_top10_p[b])
            c_boxes_i = clean_dec_top10_boxes[gi]
            a_boxes_i = a_topm_boxes[b]
            pw_l1 = np.sum(np.abs(c_boxes_i[:, None, :] - a_boxes_i[None, :, :]), axis=-1)
            dec_box_drift = float(np.mean(np.min(pw_l1, axis=1)))

            per_img_rows.append({
                "image_index": int(gi),
                "unweighted_turnover": unw_turn,
                "dcg_turnover": dcg_turn,
                "evict_top15_pct": evict15,
                "post_encoder_cosine": post_cos,
                "enc_mem_drift": float(1.0 - post_cos),
                "dec_conf_drop": dec_conf_drop,
                "dec_box_drift": dec_box_drift,
            })
    return preds, per_img_rows


def _run_cv_suite(records: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Chạy song song pair-level 5-Fold CV và image-grouped 5-Fold CV (GroupKFold theo image_index)."""
    y = np.array([r["ap50_drop"] for r in records], dtype=np.float64)
    img_groups = np.array([r["image_index"] for r in records], dtype=np.int64)
    specs = {
        "unweighted_turnover_only": (
            np.array([[r["unweighted_turnover"]] for r in records], dtype=np.float64),
            ["unweighted_turnover"],
        ),
        "dcg_weighted_turnover_only": (
            np.array([[r["dcg_turnover"]] for r in records], dtype=np.float64),
            ["dcg_turnover"],
        ),
        "encoder_memory_only": (
            np.array([[r["enc_mem_drift"]] for r in records], dtype=np.float64),
            ["enc_mem_drift"],
        ),
        "decoder_output_only": (
            np.array([[r["dec_conf_drop"], r["dec_box_drift"]] for r in records], dtype=np.float64),
            ["dec_conf_drop", "dec_box_drift"],
        ),
        "joint_two_stage_encoder_plus_decoder": (
            np.array(
                [[r["enc_mem_drift"], r["dcg_turnover"], r["dec_conf_drop"], r["dec_box_drift"]] for r in records],
                dtype=np.float64,
            ),
            ["enc_mem_drift", "dcg_turnover", "dec_conf_drop", "dec_box_drift"],
        ),
    }
    pair_res: Dict[str, Any] = {}
    grp_res: Dict[str, Any] = {}
    for name, (X, fnames) in specs.items():
        pair_res[name] = fit_ols_with_cv(X, y, fnames, cv_mode="kfold", n_folds=5, seed=RANDOM_SEED, groups=None)
        grp_res[name] = fit_ols_with_cv(X, y, fnames, cv_mode="kfold", n_folds=5, seed=RANDOM_SEED, groups=img_groups)
    return {
        "subset": label,
        "n_pairs": int(len(records)),
        "n_unique_images": int(len(np.unique(img_groups))),
        "pair_level_5fold": pair_res,
        "image_grouped_5fold": grp_res,
    }


def run_verification(
    model_key: str,
    folder_image: str,
    annotations_file: str,
    n_samples: int = 500,
    batch_size: int = 10,
    output_dir: Path = Path("outputs/summary_json"),
) -> Dict[str, Any]:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    chosen_model = resolve_model_name(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== [Task 10 Reviewer Verification] Model: {chosen_model} | N={n_samples} | Device: {device} ===")

    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()
    model = wrapper.model
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"

    dataset = FlexibleCOCODataset(
        folder_image=folder_image,
        annotations_file=annotations_file,
        img_size=get_img_size(),
        id2label=wrapper.model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=n_samples,
    )
    clean_imgs = dataset.tensors
    gt_list = dataset.gt_list
    image_ids = dataset.image_ids
    resolved_hf_labels = getattr(clean_imgs, "hf_labels", None)

    # Bước 0: Tính sạch tham chiếu
    clean_preds: List[Dict[str, np.ndarray]] = []
    clean_topk_ind: List[np.ndarray] = []
    clean_enc_scores: List[np.ndarray] = []
    clean_top15_idx: List[np.ndarray] = []
    clean_dec_top10_conf: List[float] = []
    clean_dec_top10_boxes: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(n_samples, start + batch_size)
            c_sub = clean_imgs[start:end]
            if hasattr(c_sub, "to"):
                c_sub = c_sub.to(device)
            out = model(c_sub)
            clean_preds.extend(postprocess_rtdetr_predictions(out.logits, out.pred_boxes, mode=pp_mode, max_dets=100))

            dec_probs = torch.sigmoid(out.logits) if is_sigmoid else torch.softmax(out.logits, dim=-1)[..., :-1]
            dec_max_p, _ = dec_probs.max(dim=-1)
            k_dec = min(10, dec_max_p.shape[1])
            c_top_dec_p, c_top_dec_idx = torch.topk(dec_max_p, k=k_dec, dim=-1)
            c_top_dec_boxes = torch.gather(out.pred_boxes, 1, c_top_dec_idx.unsqueeze(-1).expand(-1, -1, 4)).cpu().numpy()
            clean_dec_top10_conf.extend(c_top_dec_p.mean(dim=-1).cpu().numpy().tolist())
            clean_dec_top10_boxes.extend([c_top_dec_boxes[b] for b in range(end - start)])

            c_comp = extract_encoder_components(model, c_sub)
            c_ind = c_comp["topk_ind"].cpu().numpy()
            c_enc_sc = torch.sigmoid(c_comp["enc_outputs_class"]).max(dim=-1).values
            c_top15 = torch.topk(c_enc_sc, k=min(15, c_enc_sc.shape[1]), dim=-1).indices.cpu().numpy()
            c_enc_np = c_enc_sc.cpu().numpy()
            for b in range(end - start):
                clean_topk_ind.append(c_ind[b])
                clean_enc_scores.append(c_enc_np[b])
                clean_top15_idx.append(c_top15[b])

    clean_eval = evaluate_coco_predictions(clean_preds, gt_list)
    clean_ap50_per_img, _ = compute_per_image_coco_aps(clean_preds, gt_list)
    print(f"Clean N={n_samples}: mAP@50={clean_eval['mAP@50']:.2f}% | mAP@50:95={clean_eval['mAP@50:95']:.2f}%")

    # =========================================================================
    # EXP 1: Biến thể mạnh hơn L_suppr-only trên 6 ngân sách eps in {0.5..16}/255
    # =========================================================================
    eps_list = [0.5 / 255.0, 1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 16.0 / 255.0]
    suppr_only_sweep: Dict[str, Any] = {}
    print("\n--- [Exp 1] AQSM L_suppr-only (lambda_rank=0, lambda_elev=0) 6-budget sweep (T=20) ---")
    for eps in eps_list:
        eps_val_255 = eps * 255.0
        eps_label = f"{eps_val_255:g}/255"
        step_i, alpha_i = resolve_pgd_schedule(eps, base_steps=20, legacy_low_eps_steps=False)
        attacker = DETRAttackGenerator(wrapper, epsilon=eps, alpha=alpha_i, num_steps=step_i)
        all_preds: List[Dict[str, np.ndarray]] = []
        all_rows: List[Dict[str, float]] = []
        t0 = time.time()
        for start in tqdm(range(0, n_samples, batch_size), desc=f"L_suppr-only {eps_label}", leave=False):
            end = min(n_samples, start + batch_size)
            c_sub = clean_imgs[start:end]
            if hasattr(c_sub, "to"):
                c_sub = c_sub.to(device)
            b_ids = list(image_ids[start:end])
            adv_sub = attacker.generate_query_selection_attack(
                c_sub,
                lambda_rank=0.0,
                lambda_elev=0.0,
                bg_seed=42,
                restarts=1,
                image_ids=b_ids,
            )
            preds_b, rows_b = _eval_batch_metrics(
                model, c_sub, adv_sub, clean_topk_ind, clean_enc_scores, clean_top15_idx,
                clean_dec_top10_conf, clean_dec_top10_boxes, start, pp_mode, is_sigmoid,
            )
            all_preds.extend(preds_b)
            all_rows.extend(rows_b)
        m = evaluate_coco_predictions(all_preds, gt_list)
        rec = {
            "epsilon_label": eps_label,
            "pgd_steps": step_i,
            "mAP@50": round(float(m["mAP@50"]), 2),
            "mAP@50:95": round(float(m["mAP@50:95"]), 2),
            "unweighted_turnover_pct": round(float(np.mean([r["unweighted_turnover"] for r in all_rows])), 2),
            "dcg_turnover_pct": round(float(np.mean([r["dcg_turnover"] for r in all_rows])), 2),
            "evict_top15_pct": round(float(np.mean([r["evict_top15_pct"] for r in all_rows])), 2),
            "post_encoder_cosine": round(float(np.mean([r["post_encoder_cosine"] for r in all_rows])), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        suppr_only_sweep[eps_label] = rec
        print(f"  eps={eps_label:7s} -> mAP@50={rec['mAP@50']:5.2f}% | Turn={rec['unweighted_turnover_pct']:5.2f}% | Evict15={rec['evict_top15_pct']:5.2f}% | Cos={rec['post_encoder_cosine']:.4f}")

    # =========================================================================
    # EXP 2: Image-Grouped 5-Fold CV (GroupKFold theo image_index) cho hồi quy 2 tầng
    # =========================================================================
    print("\n--- [Exp 2] Per-Image Two-Stage Regression (Pair-level vs Image-Grouped 5-Fold CV) ---")
    active_families = ["aqsm", "mem_reg_aqsm", "pure_memory", "enc_attn", "vanishing", "fabrication", "taskpgd"]
    per_img_records_active: List[Dict[str, Any]] = []
    per_img_records_with_null: List[Dict[str, Any]] = []

    for eps_int in (4, 16):
        eps = eps_int / 255.0
        step_i, alpha_i = resolve_pgd_schedule(eps, base_steps=20, legacy_low_eps_steps=False)
        attacker = DETRAttackGenerator(wrapper, epsilon=eps, alpha=alpha_i, num_steps=step_i)
        for atk in active_families:
            all_preds = []
            all_rows = []
            for start in tqdm(range(0, n_samples, batch_size), desc=f"CV {atk} eps={eps_int}", leave=False):
                end = min(n_samples, start + batch_size)
                c_sub = clean_imgs[start:end]
                if hasattr(c_sub, "to"):
                    c_sub = c_sub.to(device)
                b_ids = list(image_ids[start:end])
                b_hf = resolved_hf_labels[start:end] if resolved_hf_labels is not None else None
                adv_sub = _dispatch_attack_batch(
                    attacker, atk, c_sub, restarts=1, b_ids=b_ids, b_hf=b_hf, seed=RANDOM_SEED
                )
                preds_b, rows_b = _eval_batch_metrics(
                    model, c_sub, adv_sub, clean_topk_ind, clean_enc_scores, clean_top15_idx,
                    clean_dec_top10_conf, clean_dec_top10_boxes, start, pp_mode, is_sigmoid,
                )
                all_preds.extend(preds_b)
                all_rows.extend(rows_b)
            ap50_vec, _ = compute_per_image_coco_aps(all_preds, gt_list)
            for idx_i, row in enumerate(all_rows):
                if np.isfinite(clean_ap50_per_img[idx_i]) and np.isfinite(ap50_vec[idx_i]):
                    rec_item = {
                        "image_index": int(idx_i),
                        "attack": atk,
                        "eps_int": eps_int,
                        "ap50_drop": float(clean_ap50_per_img[idx_i] - ap50_vec[idx_i]),
                        "unweighted_turnover": row["unweighted_turnover"],
                        "dcg_turnover": row["dcg_turnover"],
                        "enc_mem_drift": row["enc_mem_drift"],
                        "dec_conf_drop": row["dec_conf_drop"],
                        "dec_box_drift": row["dec_box_drift"],
                    }
                    per_img_records_active.append(rec_item)
                    per_img_records_with_null.append(rec_item)

        for idx_i in range(n_samples):
            if np.isfinite(clean_ap50_per_img[idx_i]):
                per_img_records_with_null.append({
                    "image_index": int(idx_i),
                    "attack": "stationary_null",
                    "eps_int": eps_int,
                    "ap50_drop": 0.0,
                    "unweighted_turnover": 0.0,
                    "dcg_turnover": 0.0,
                    "enc_mem_drift": 0.0,
                    "dec_conf_drop": 0.0,
                    "dec_box_drift": 0.0,
                })

    cv_active = _run_cv_suite(per_img_records_active, "7_active_families_x_eps4_16")
    cv_with_null = _run_cv_suite(per_img_records_with_null, "8_families_incl_stationary_null_x_eps4_16")
    for tag, cv_d in [("7 active families", cv_active), ("8 families (incl. null)", cv_with_null)]:
        print(f"  [{tag}] n={cv_d['n_pairs']} pairs, {cv_d['n_unique_images']} images:")
        for mkey in ["unweighted_turnover_only", "dcg_weighted_turnover_only", "encoder_memory_only", "decoder_output_only", "joint_two_stage_encoder_plus_decoder"]:
            p_r2 = cv_d["pair_level_5fold"][mkey]["r2_cv"]
            g_r2 = cv_d["image_grouped_5fold"][mkey]["r2_cv"]
            print(f"    {mkey:38s}: pair-5fold={p_r2:.4f} | image-grouped-5fold={g_r2:.4f}")

    # =========================================================================
    # EXP 3: Kiểm chứng khởi tạo PGD cho pure_memory (zero-start vs random-start)
    # =========================================================================
    print("\n--- [Exp 3] Pure Memory-Disruption PGD Init Check (zero-start vs random-start U[-eps, eps], eps=16/255, T=15) ---")
    attacker_16 = DETRAttackGenerator(wrapper, epsilon=16.0 / 255.0, alpha=2.0 / 255.0, num_steps=15)
    pure_mem_init_results: Dict[str, Any] = {}
    for init_mode, use_rand in [("zero_start", False), ("random_start_uniform", True)]:
        all_preds = []
        all_rows = []
        step0_list: List[Dict[str, float]] = []
        for start in tqdm(range(0, n_samples, batch_size), desc=f"pure_memory {init_mode}", leave=False):
            end = min(n_samples, start + batch_size)
            c_sub = clean_imgs[start:end]
            if hasattr(c_sub, "to"):
                c_sub = c_sub.to(device)
            b_ids = list(image_ids[start:end])
            adv_sub, s0 = _generate_pure_memory_with_init(
                attacker_16, c_sub, steps=15, alpha=2.0 / 255.0, random_start=use_rand, image_ids=b_ids
            )
            step0_list.append(s0)
            preds_b, rows_b = _eval_batch_metrics(
                model, c_sub, adv_sub, clean_topk_ind, clean_enc_scores, clean_top15_idx,
                clean_dec_top10_conf, clean_dec_top10_boxes, start, pp_mode, is_sigmoid,
            )
            all_preds.extend(preds_b)
            all_rows.extend(rows_b)
        m = evaluate_coco_predictions(all_preds, gt_list)
        pure_mem_init_results[init_mode] = {
            "mAP@50": round(float(m["mAP@50"]), 2),
            "mAP@50:95": round(float(m["mAP@50:95"]), 2),
            "unweighted_turnover_pct": round(float(np.mean([r["unweighted_turnover"] for r in all_rows])), 2),
            "top300_overlap_pct": round(100.0 - float(np.mean([r["unweighted_turnover"] for r in all_rows])), 2),
            "evict_top15_pct": round(float(np.mean([r["evict_top15_pct"] for r in all_rows])), 2),
            "post_encoder_cosine": round(float(np.mean([r["post_encoder_cosine"] for r in all_rows])), 4),
            "step0_max_abs_grad_median": float(np.median([s["max_abs_grad"] for s in step0_list])),
            "step0_nonzero_grad_frac_mean": round(float(np.mean([s["nonzero_grad_frac"] for s in step0_list])), 4),
            "step0_mean_cos": round(float(np.mean([s["mean_cos_t0"] for s in step0_list])), 6),
        }
        print(f"  {init_mode:22s}: mAP@50={pure_mem_init_results[init_mode]['mAP@50']:.2f}% | Evict15={pure_mem_init_results[init_mode]['evict_top15_pct']:.2f}% | Cos={pure_mem_init_results[init_mode]['post_encoder_cosine']:.4f} | t0_grad_nz={pure_mem_init_results[init_mode]['step0_nonzero_grad_frac_mean']:.4f} (max={pure_mem_init_results[init_mode]['step0_max_abs_grad_median']:.2e})")

    summary = {
        "experiment": "Task 10: Reviewer Verification (L_suppr-only Sweep, Image-Grouped 5-Fold CV, Pure-Memory PGD Init)",
        "model": chosen_model,
        "n_samples": n_samples,
        "clean_baseline": {
            "mAP@50": round(float(clean_eval["mAP@50"]), 2),
            "mAP@50:95": round(float(clean_eval["mAP@50:95"]), 2),
        },
        "aqsm_suppr_only_sweep_t20": suppr_only_sweep,
        "per_image_cv_7_active_families": cv_active,
        "per_image_cv_8_families_with_null": cv_with_null,
        "pure_memory_pgd_init_eps16_t15": pure_mem_init_results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"reviewer_verification_{model_key.lower()}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved {out_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 10 Reviewer Verification on GPU")
    parser.add_argument("--model", type=str, default="r18", choices=["r18", "r50"])
    parser.add_argument("--folder_image", type=str, required=True)
    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--n_samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="outputs/summary_json")
    args = parser.parse_args()
    run_verification(
        model_key=args.model,
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
