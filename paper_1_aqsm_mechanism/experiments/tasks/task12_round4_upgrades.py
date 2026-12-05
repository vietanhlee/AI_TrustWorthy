# -*- coding: utf-8 -*-
"""
Task 12: Nâng cấp thực nghiệm theo phản biện Round 4 (Paper 1 - RT-DETR AQSM)
Chạy trên GPU (Vast.ai RTX 4090) cho cả RT-DETR-R18VD và RT-DETR-R50VD, bao gồm 3 mô-đun:
  1. Module A (Published & Objective-Matched Baselines, N=500, 6 ngân sách eps in {0.5..16}/255, T=20):
     - `tog_vanishing`: TOG-Vanishing công bố bởi Chow et al. (2020), tối thiểu hóa BCE đối với nhãn 0
       trên toàn bộ N_q=300 decoder classification logits (label-free).
     - `dag_mislabel`: DAG công bố bởi Xie et al. (2017) thích nghi cho DETR, dìm lớp sạch top-1 c*
       và đẩy lớp sai xác định c' = (c* + 1) mod C trên các foreground queries đang hoạt động (label-free).
     - `enc_tog_vanishing`: Biến thể ĐỒNG MỤC TIÊU (Objective-Matched) ở tầng Encoder của `tog_vanishing` —
       dùng CHÍNH XÁC CÙNG hàm mất mát BCE label-free trên động top-300 encoder candidate logits
       (không có C_real proxy, không ranking hinge, không nâng nền), tách bạch trực tiếp hiệu ứng bề mặt
       Encoder vs Decoder khỏi thiết kế riêng của AQSM.
  2. Module B (Per-Image Regression Dataset, N=500, T=20, eps in {0.5, 4, 16}/255):
     - Xuất raw CSV cấp từng ảnh cho toàn bộ 10 họ tấn công hoạt động (7 họ cũ + 3 họ mới ở Module A)
       để chạy hậu nghiệm grouped bootstrap 95% CI cho Delta R^2_cv, VIF đa cộng tuyến,
       mô hình phi tuyến (HistGradientBoosting), và kiểm chứng miền chưa bão hòa (eps=0.5/255).
  3. Module C (Extended Exact IoU-Drop-Matched Center vs Scale Sweep trên toàn bộ N=4,500):
     - Mở rộng `task11` tới Delta_IoU_ref in {0.50, 0.65, 0.80, 0.90} dưới bộ nhớ sạch đóng băng,
       tính cả pooled mAP@50 / mAP@50:95 lẫn paired bootstrap 95% CI (1,000 lần) cho hiệu tuyệt đối
       giữa kênh dịch tâm và kênh đổi kích thước trên cấp từng ảnh (per-image COCO AP@50).
"""

import argparse
import csv
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
    extract_encoder_components,
    run_decoder_from_components,
)
from paper_1_aqsm_mechanism.experiments.config import (
    RANDOM_SEED,
    get_img_size,
    resolve_model_name,
    resolve_pgd_schedule,
)
from paper_1_aqsm_mechanism.experiments.tasks.task5_matched_sweep import (
    _dispatch_attack_batch,
)
from paper_1_aqsm_mechanism.experiments.tasks.task10_reviewer_verification import (
    _eval_batch_metrics,
)
from paper_1_aqsm_mechanism.experiments.tasks.task11_iou_matched_sensitivity import (
    _pairwise_paired_iou_cxcywh,
    perturb_center_exact_iou,
    perturb_scale_exact_iou,
)


# =============================================================================
# CÁC HÀM SINH TẤN CÔNG CÔNG BỐ & ĐỒNG MỤC TIÊU (MODULE A)
# =============================================================================

@torch.enable_grad()
def generate_tog_vanishing_batch(
    model: Any,
    images: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    is_sigmoid: bool = True,
) -> torch.Tensor:
    """
    TOG-Vanishing (Chow et al., IEEE TPS-ISA 2020):
    Tối thiểu hóa binary cross-entropy với nhãn 0 (không có đối tượng) trên toàn bộ N_q=300
    decoder classification logits: L = mean(softplus(L_dec)) đối với sigmoid RT-DETR.
    """
    model.eval()
    orig = images.clone().detach()
    adv = orig.clone().detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        out = model(pixel_values=adv, return_dict=True)
        logits = out.logits  # [B, N_q, C]
        if is_sigmoid:
            # Objectness-equivalent BCE(max_c sigmoid(z), 0) = softplus(max_c z) trên toàn bộ N_q=300 queries
            max_logits = logits.max(dim=-1).values
            loss = F.softplus(max_logits).mean()
        else:
            probs = F.softmax(logits, dim=-1)[..., :-1].max(dim=-1).values
            loss = (-torch.log(torch.clamp(1.0 - probs, min=1e-7))).mean()
        model.zero_grad()
        if adv.grad is not None:
            adv.grad.zero_()
        loss.backward()
        with torch.no_grad():
            g_sign = adv.grad.sign() if adv.grad is not None else torch.zeros_like(adv)
            adv = adv - alpha * g_sign
            delta = torch.clamp(adv - orig, min=-epsilon, max=epsilon)
            adv = torch.clamp(orig + delta, min=0.0, max=1.0).detach()
    return adv


@torch.enable_grad()
def generate_enc_tog_vanishing_batch(
    model: Any,
    images: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    top_k: int = 300,
) -> torch.Tensor:
    """
    Objective-Matched Encoder BCE Vanishing (`enc_tog_vanishing`):
    Sử dụng CHÍNH XÁC CÙNG hàm mất mát label-free BCE(sigmoid(z), 0) = softplus(z) như `tog_vanishing`
    trên đúng K=300 ứng viên encoder có điểm lớn nhất ở mỗi bước t (dynamic top-K selection head),
    hoàn toàn KHÔNG dùng C_real proxy, KHÔNG ranking margin hinge, KHÔNG nâng nền.
    """
    model.eval()
    orig = images.clone().detach()
    adv = orig.clone().detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        out = model(pixel_values=adv, return_dict=True)
        enc_logits = out.enc_outputs_class  # [B, S, C]
        max_enc_logits, _ = enc_logits.max(dim=-1)  # [B, S]
        k_eff = min(int(top_k), enc_logits.shape[1])
        topk_vals, _ = torch.topk(max_enc_logits, k=k_eff, dim=-1)
        loss = F.softplus(topk_vals).mean()
        model.zero_grad()
        if adv.grad is not None:
            adv.grad.zero_()
        loss.backward()
        with torch.no_grad():
            g_sign = adv.grad.sign() if adv.grad is not None else torch.zeros_like(adv)
            adv = adv - alpha * g_sign
            delta = torch.clamp(adv - orig, min=-epsilon, max=epsilon)
            adv = torch.clamp(orig + delta, min=0.0, max=1.0).detach()
    return adv


@torch.enable_grad()
def generate_dag_mislabel_batch(
    model: Any,
    images: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    is_sigmoid: bool = True,
    k_fg: int = 15,
    k_active: int = 30,
) -> torch.Tensor:
    """
    DAG Mislabeling (Xie et al., ICCV 2017) thích nghi bất biến hoán vị cho DETR:
    - Lấy top-k_fg hộp dự đoán sạch có độ tự tin cao nhất làm tập foreground (label-free),
      ghi nhận lớp sạch c*_j và gán lớp đích sai xác định c'_j = (c*_j + 1) mod C.
    - Ở mỗi bước PGD, ghép top-k_active decoder queries hiện tại tới hộp sạch gần nhất theo L1,
      đồng thời dìm lớp sạch c* (softplus(z_{c*})) và nâng lớp sai c' (softplus(-z_{c'})).
    """
    model.eval()
    orig = images.clone().detach()
    with torch.no_grad():
        c_out = model(pixel_values=orig, return_dict=True)
        c_logits = c_out.logits  # [B, N_q, C]
        num_classes = c_logits.shape[-1] if is_sigmoid else (c_logits.shape[-1] - 1)
        c_probs = torch.sigmoid(c_logits) if is_sigmoid else F.softmax(c_logits, dim=-1)[..., :-1]
        c_max_p, c_cls = c_probs.max(dim=-1)  # [B, N_q]
        k_fg_eff = min(int(k_fg), c_max_p.shape[1])
        _, fg_idx = torch.topk(c_max_p, k=k_fg_eff, dim=-1)  # [B, k_fg]
        clean_fg_boxes = torch.gather(
            c_out.pred_boxes, 1, fg_idx.unsqueeze(-1).expand(-1, -1, 4)
        ).detach()  # [B, k_fg, 4]
        clean_fg_cls = torch.gather(c_cls, 1, fg_idx).detach()  # [B, k_fg]
        wrong_fg_cls = (clean_fg_cls + 1) % num_classes  # [B, k_fg]

    adv = orig.clone().detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        out = model(pixel_values=adv, return_dict=True)
        logits = out.logits  # [B, N_q, C]
        cls_logits = logits if is_sigmoid else logits[..., :-1]
        with torch.no_grad():
            probs_cur = torch.sigmoid(cls_logits) if is_sigmoid else F.softmax(logits, dim=-1)[..., :-1]
            max_p_cur, _ = probs_cur.max(dim=-1)
            k_act_eff = min(int(k_active), max_p_cur.shape[1])
            _, act_idx = torch.topk(max_p_cur, k=k_act_eff, dim=-1)  # [B, k_act]
            act_boxes = torch.gather(
                out.pred_boxes, 1, act_idx.unsqueeze(-1).expand(-1, -1, 4)
            )  # [B, k_act, 4]
            # Ghép từng query đang hoạt động với hộp sạch gần nhất theo khoảng cách L1
            dist_l1 = torch.cdist(act_boxes, clean_fg_boxes, p=1)  # [B, k_act, k_fg]
            nearest_j = dist_l1.argmin(dim=-1)  # [B, k_act]
            tgt_clean_cls = torch.gather(clean_fg_cls, 1, nearest_j)  # [B, k_act]
            tgt_wrong_cls = torch.gather(wrong_fg_cls, 1, nearest_j)  # [B, k_act]

        act_logits = torch.gather(
            cls_logits, 1, act_idx.unsqueeze(-1).expand(-1, -1, cls_logits.shape[-1])
        )  # [B, k_act, C]
        z_clean = torch.gather(act_logits, 2, tgt_clean_cls.unsqueeze(-1)).squeeze(-1)
        z_wrong = torch.gather(act_logits, 2, tgt_wrong_cls.unsqueeze(-1)).squeeze(-1)
        loss = (F.softplus(z_clean) + 0.5 * F.softplus(-z_wrong)).mean()

        model.zero_grad()
        if adv.grad is not None:
            adv.grad.zero_()
        loss.backward()
        with torch.no_grad():
            g_sign = adv.grad.sign() if adv.grad is not None else torch.zeros_like(adv)
            adv = adv - alpha * g_sign
            delta = torch.clamp(adv - orig, min=-epsilon, max=epsilon)
            adv = torch.clamp(orig + delta, min=0.0, max=1.0).detach()
    return adv


def _paired_bootstrap_ci(
    diff_vec: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Tuple[float, List[float]]:
    """Tính trung bình ghép cặp và khoảng tin cậy percentile bootstrap 95% (bỏ NaN)."""
    valid = diff_vec[np.isfinite(diff_vec)]
    if len(valid) == 0:
        return 0.0, [0.0, 0.0]
    rng = np.random.RandomState(seed)
    n = len(valid)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        means[b] = float(np.mean(valid[idx]))
    return float(np.mean(valid)), [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


# =============================================================================
# PIPELINE CHÍNH CHO TỪNG CHECKPOINT (R18VD / R50VD)
# =============================================================================

def run_task12(
    model_key: str,
    folder_image: str,
    annotations_file: str,
    n_sweep: int = 500,
    n_iou: int = 4500,
    batch_size_pgd: int = 16,
    batch_size_iou: int = 32,
    output_dir: Path = Path("outputs/summary_json"),
    raw_csv_dir: Path = Path("outputs/raw_csv"),
    skip_module_c: bool = False,
) -> Dict[str, Any]:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.backends.cudnn.benchmark = True

    chosen_model = resolve_model_name(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== [Task 12 Round-4 Upgrades] Model: {chosen_model} | N_sweep={n_sweep} | N_iou={n_iou} | Device: {device} ===")

    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()
    model = wrapper.model
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"

    # -------------------------------------------------------------------------
    # Nạp tập N_sweep=500 cho Module A và Module B
    # -------------------------------------------------------------------------
    ds_sweep = FlexibleCOCODataset(
        folder_image=folder_image,
        annotations_file=annotations_file,
        img_size=get_img_size(),
        id2label=wrapper.model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=n_sweep,
    )
    clean_imgs = ds_sweep.tensors
    gt_list = ds_sweep.gt_list
    image_ids = ds_sweep.image_ids
    resolved_hf_labels = getattr(clean_imgs, "hf_labels", None)

    clean_preds: List[Dict[str, np.ndarray]] = []
    clean_topk_ind: List[np.ndarray] = []
    clean_enc_scores: List[np.ndarray] = []
    clean_top15_idx: List[np.ndarray] = []
    clean_dec_top10_conf: List[float] = []
    clean_dec_top10_boxes: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_sweep, batch_size_pgd):
            end = min(n_sweep, start + batch_size_pgd)
            c_sub = clean_imgs[start:end]
            if hasattr(c_sub, "to"):
                c_sub = c_sub.to(device)
            out = model(c_sub)
            clean_preds.extend(postprocess_rtdetr_predictions(out.logits, out.pred_boxes, mode=pp_mode, max_dets=100))

            dec_probs = torch.sigmoid(out.logits) if is_sigmoid else F.softmax(out.logits, dim=-1)[..., :-1]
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
    print(f"Clean N={n_sweep}: mAP@50={clean_eval['mAP@50']:.2f}% | mAP@50:95={clean_eval['mAP@50:95']:.2f}%")

    # Danh sách dòng hồi quy cấp từng ảnh (ghi ra CSV cho hậu nghiệm bootstrap/phi tuyến)
    regression_csv_rows: List[Dict[str, Any]] = []

    def _append_reg_rows(
        atk_name: str,
        eps_label: str,
        eps_val_255: float,
        all_preds: List[Dict[str, np.ndarray]],
        all_rows: List[Dict[str, float]],
    ) -> None:
        ap50_vec, _ = compute_per_image_coco_aps(all_preds, gt_list)
        for idx_i, row in enumerate(all_rows):
            if np.isfinite(clean_ap50_per_img[idx_i]) and np.isfinite(ap50_vec[idx_i]):
                regression_csv_rows.append({
                    "image_index": int(idx_i),
                    "image_id": int(image_ids[idx_i]),
                    "attack": atk_name,
                    "eps_label": eps_label,
                    "eps_255": float(eps_val_255),
                    "clean_ap50": round(float(clean_ap50_per_img[idx_i]), 6),
                    "adv_ap50": round(float(ap50_vec[idx_i]), 6),
                    "ap50_drop": round(float(clean_ap50_per_img[idx_i] - ap50_vec[idx_i]), 6),
                    "unweighted_turnover": round(float(row["unweighted_turnover"]), 6),
                    "dcg_turnover": round(float(row["dcg_turnover"]), 6),
                    "evict_top15_pct": round(float(row["evict_top15_pct"]), 6),
                    "post_encoder_cosine": round(float(row["post_encoder_cosine"]), 6),
                    "enc_mem_drift": round(float(row["enc_mem_drift"]), 6),
                    "dec_conf_drop": round(float(row["dec_conf_drop"]), 6),
                    "dec_box_drift": round(float(row["dec_box_drift"]), 6),
                })

    # -------------------------------------------------------------------------
    # MODULE A: 3 Published & Objective-Matched Baselines x 6 ngân sách (T=20)
    # -------------------------------------------------------------------------
    eps_list_6 = [0.5 / 255.0, 1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 16.0 / 255.0]
    new_attacks = ["tog_vanishing", "dag_mislabel", "enc_tog_vanishing"]
    published_sweep: Dict[str, Dict[str, Any]] = {a: {} for a in new_attacks}

    print("\n--- [Module A] Published & Objective-Matched 6-Budget Sweep (N=500, T=20) ---")
    for atk_name in new_attacks:
        for eps in eps_list_6:
            eps_val_255 = eps * 255.0
            eps_label = f"{eps_val_255:g}/255"
            step_i, alpha_i = resolve_pgd_schedule(eps, base_steps=20, legacy_low_eps_steps=False)
            all_preds = []
            all_rows = []
            t0 = time.time()
            for start in tqdm(range(0, n_sweep, batch_size_pgd), desc=f"{atk_name} {eps_label}", leave=False):
                end = min(n_sweep, start + batch_size_pgd)
                c_sub = clean_imgs[start:end]
                if hasattr(c_sub, "to"):
                    c_sub = c_sub.to(device)
                if atk_name == "tog_vanishing":
                    adv_sub = generate_tog_vanishing_batch(model, c_sub, eps, alpha_i, step_i, is_sigmoid=is_sigmoid)
                elif atk_name == "dag_mislabel":
                    adv_sub = generate_dag_mislabel_batch(model, c_sub, eps, alpha_i, step_i, is_sigmoid=is_sigmoid)
                else:
                    adv_sub = generate_enc_tog_vanishing_batch(model, c_sub, eps, alpha_i, step_i, top_k=300)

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
                "dec_conf_drop": round(float(np.mean([r["dec_conf_drop"] for r in all_rows])), 4),
                "dec_box_drift": round(float(np.mean([r["dec_box_drift"] for r in all_rows])), 4),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            published_sweep[atk_name][eps_label] = rec
            print(
                f"  [{atk_name:18s}] eps={eps_label:7s} -> mAP@50={rec['mAP@50']:5.2f}% | "
                f"Turn={rec['unweighted_turnover_pct']:5.2f}% | Evict15={rec['evict_top15_pct']:5.2f}% | "
                f"Cos={rec['post_encoder_cosine']:.4f} ({rec['elapsed_sec']:.1f}s)"
            )
            if eps_val_255 in (0.5, 4.0, 16.0):
                _append_reg_rows(atk_name, eps_label, eps_val_255, all_preds, all_rows)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # MODULE B: Xuất per-image CSV cho 7 họ cũ ở eps in {0.5, 4, 16}/255 (T=20)
    # -------------------------------------------------------------------------
    print("\n--- [Module B] Per-Image Regression CSV for 7 Active Families at eps in {0.5, 4, 16}/255 ---")
    existing_7 = ["aqsm", "mem_reg_aqsm", "pure_memory", "enc_attn", "vanishing", "fabrication", "taskpgd"]
    for eps_val_255 in (0.5, 4.0, 16.0):
        eps = eps_val_255 / 255.0
        eps_label = f"{eps_val_255:g}/255"
        step_i, alpha_i = resolve_pgd_schedule(eps, base_steps=20, legacy_low_eps_steps=False)
        attacker = DETRAttackGenerator(wrapper, epsilon=eps, alpha=alpha_i, num_steps=step_i)
        for atk_name in existing_7:
            all_preds = []
            all_rows = []
            t0 = time.time()
            for start in tqdm(range(0, n_sweep, batch_size_pgd), desc=f"Reg {atk_name} {eps_label}", leave=False):
                end = min(n_sweep, start + batch_size_pgd)
                c_sub = clean_imgs[start:end]
                if hasattr(c_sub, "to"):
                    c_sub = c_sub.to(device)
                b_ids = list(image_ids[start:end])
                b_hf = resolved_hf_labels[start:end] if resolved_hf_labels is not None else None
                adv_sub = _dispatch_attack_batch(
                    attacker, atk_name, c_sub, restarts=1, b_ids=b_ids, b_hf=b_hf, seed=RANDOM_SEED
                )
                preds_b, rows_b = _eval_batch_metrics(
                    model, c_sub, adv_sub, clean_topk_ind, clean_enc_scores, clean_top15_idx,
                    clean_dec_top10_conf, clean_dec_top10_boxes, start, pp_mode, is_sigmoid,
                )
                all_preds.extend(preds_b)
                all_rows.extend(rows_b)
            _append_reg_rows(atk_name, eps_label, eps_val_255, all_preds, all_rows)
            print(f"  [Reg {atk_name:14s}] eps={eps_label:7s} collected ({time.time() - t0:.1f}s)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_csv_dir.mkdir(parents=True, exist_ok=True)
    reg_csv_path = raw_csv_dir / f"per_image_regression_{model_key.lower()}_r4.csv"
    if regression_csv_rows:
        fieldnames = list(regression_csv_rows[0].keys())
        with open(reg_csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(regression_csv_rows)
        print(f"  [SAVED] {reg_csv_path} ({len(regression_csv_rows)} rows)")

    # Giải phóng RAM tập sweep trước khi nạp N=4,500
    del ds_sweep, clean_imgs, gt_list, clean_preds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # -------------------------------------------------------------------------
    # MODULE C: Extended Exact IoU-Drop Sweep (0.50, 0.65, 0.80, 0.90) trên N=4,500
    # -------------------------------------------------------------------------
    iou_ext_summary: Dict[str, Any] = {}
    if not skip_module_c:
        print(f"\n--- [Module C] Extended IoU-Drop Center vs Scale Sweep (N={n_iou}, Delta_IoU in {{0.50, 0.65, 0.80, 0.90}}) ---")
        ds_iou = FlexibleCOCODataset(
            folder_image=folder_image,
            annotations_file=annotations_file,
            img_size=get_img_size(),
            id2label=wrapper.model.config.id2label,
            lazy_tensors=True,
            device=device,
            max_samples=n_iou,
        )
        imgs_4500 = ds_iou.tensors
        gt_4500 = ds_iou.gt_list

        delta_ious = [0.50, 0.65, 0.80, 0.90]
        branches: List[str] = ["clean"]
        for d in delta_ious:
            tag = f"{int(round(d * 100)):02d}"
            branches.append(f"center_diou_{tag}")
            branches.append(f"scale_diou_{tag}")

        preds_by_branch: Dict[str, List[Dict[str, np.ndarray]]] = {b: [] for b in branches}
        realized_diou_acc: Dict[str, List[float]] = {b: [] for b in branches if b != "clean"}
        realized_l2_acc: Dict[str, List[float]] = {b: [] for b in branches if b != "clean"}

        rng_center = np.random.RandomState(RANDOM_SEED + 4000)
        rng_scale = np.random.RandomState(RANDOM_SEED + 5000)
        t_iou = time.time()

        with torch.no_grad():
            for start in tqdm(range(0, n_iou, batch_size_iou), desc=f"Module C IoU ({model_key})"):
                end = min(n_iou, start + batch_size_iou)
                c_sub = imgs_4500[start:end]
                if hasattr(c_sub, "to"):
                    c_sub = c_sub.to(device)
                c_comp = extract_encoder_components(model, c_sub)
                frozen_target = c_comp["target"]
                frozen_source = c_comp["source_flatten"]
                clean_ref_logits = c_comp["init_reference_points"]
                c_ref_np = torch.sigmoid(clean_ref_logits).detach().cpu().numpy()

                dec_clean = run_decoder_from_components(
                    model=model,
                    target=frozen_target,
                    source_flatten=frozen_source,
                    init_reference_points=clean_ref_logits,
                    spatial_shapes=c_comp["spatial_shapes"],
                    spatial_shapes_list=c_comp["spatial_shapes_list"],
                    level_start_index=c_comp["level_start_index"],
                )
                preds_by_branch["clean"].extend(
                    postprocess_rtdetr_predictions(dec_clean["logits"], dec_clean["pred_boxes"], mode=pp_mode, max_dets=100)
                )

                for d in delta_ious:
                    tag = f"{int(round(d * 100)):02d}"
                    for mode_name, fn, rng_obj in [
                        (f"center_diou_{tag}", perturb_center_exact_iou, rng_center),
                        (f"scale_diou_{tag}", perturb_scale_exact_iou, rng_scale),
                    ]:
                        pert_np = fn(c_ref_np, d, rng_obj)
                        ious_real = _pairwise_paired_iou_cxcywh(c_ref_np, pert_np)
                        realized_diou_acc[mode_name].append(float(np.mean(1.0 - ious_real)))
                        l2_real = np.mean(np.sqrt(np.sum((pert_np - c_ref_np) ** 2, axis=-1)))
                        realized_l2_acc[mode_name].append(float(l2_real))

                        pert_safe = np.clip(pert_np, 1e-5, 1.0 - 1e-5)
                        pert_logits = torch.from_numpy(np.log(pert_safe / (1.0 - pert_safe))).to(device).float()
                        dec_p = run_decoder_from_components(
                            model=model,
                            target=frozen_target,
                            source_flatten=frozen_source,
                            init_reference_points=pert_logits,
                            spatial_shapes=c_comp["spatial_shapes"],
                            spatial_shapes_list=c_comp["spatial_shapes_list"],
                            level_start_index=c_comp["level_start_index"],
                        )
                        preds_by_branch[mode_name].extend(
                            postprocess_rtdetr_predictions(dec_p["logits"], dec_p["pred_boxes"], mode=pp_mode, max_dets=100)
                        )

        print(f"  Module C forward passes done in {time.time() - t_iou:.1f}s. Evaluating COCO mAP + per-image AP@50...")

        def _eval_branch_full(bname: str) -> Tuple[str, Dict[str, Any], np.ndarray]:
            m_pool = evaluate_coco_predictions(preds_by_branch[bname], gt_4500)
            per_img_50, _ = compute_per_image_coco_aps(preds_by_branch[bname], gt_4500)
            return bname, m_pool, np.asarray(per_img_50, dtype=np.float64)

        eval_pool: Dict[str, Dict[str, Any]] = {}
        eval_per_img: Dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=min(9, len(branches))) as ex:
            for bname, m_pool, p50 in ex.map(_eval_branch_full, branches):
                eval_pool[bname] = m_pool
                eval_per_img[bname] = p50

        clean_m50 = float(eval_pool["clean"]["mAP@50"])
        clean_m95 = float(eval_pool["clean"]["mAP@50:95"])
        clean_p50 = eval_per_img["clean"]
        rows_iou: List[Dict[str, Any]] = []
        for d in delta_ious:
            tag = f"{int(round(d * 100)):02d}"
            ck = f"center_diou_{tag}"
            sk = f"scale_diou_{tag}"
            c_m50 = float(eval_pool[ck]["mAP@50"])
            s_m50 = float(eval_pool[sk]["mAP@50"])
            c_m95 = float(eval_pool[ck]["mAP@50:95"])
            s_m95 = float(eval_pool[sk]["mAP@50:95"])

            # Paired bootstrap 95% CI trên per-image AP@50 (quy đổi sang phần trăm * 100 nếu đang ở [0,1])
            scale_factor = 100.0 if np.nanmax(clean_p50) <= 1.5 else 1.0
            c_drop_vec = (eval_per_img[ck] - clean_p50) * scale_factor
            s_drop_vec = (eval_per_img[sk] - clean_p50) * scale_factor
            gap_vec = (eval_per_img[sk] - eval_per_img[ck]) * scale_factor  # dương => scale giữ cao hơn center

            c_drop_mean, c_drop_ci = _paired_bootstrap_ci(c_drop_vec, n_boot=1000, seed=RANDOM_SEED)
            s_drop_mean, s_drop_ci = _paired_bootstrap_ci(s_drop_vec, n_boot=1000, seed=RANDOM_SEED + 1)
            gap_mean, gap_ci = _paired_bootstrap_ci(gap_vec, n_boot=1000, seed=RANDOM_SEED + 2)

            row_d = {
                "target_delta_iou": d,
                "center_realized_delta_iou": round(float(np.mean(realized_diou_acc[ck])), 4),
                "scale_realized_delta_iou": round(float(np.mean(realized_diou_acc[sk])), 4),
                "center_mAP@50": round(c_m50, 2),
                "center_mAP@50:95": round(c_m95, 2),
                "center_drop_pp_pooled": round(c_m50 - clean_m50, 2),
                "scale_mAP@50": round(s_m50, 2),
                "scale_mAP@50:95": round(s_m95, 2),
                "scale_drop_pp_pooled": round(s_m50 - clean_m50, 2),
                "pooled_gap_scale_minus_center_pp": round(s_m50 - c_m50, 2),
                "per_image_center_drop_pp": round(c_drop_mean, 2),
                "per_image_center_drop_ci95": [round(x, 2) for x in c_drop_ci],
                "per_image_scale_drop_pp": round(s_drop_mean, 2),
                "per_image_scale_drop_ci95": [round(x, 2) for x in s_drop_ci],
                "per_image_gap_scale_minus_center_pp": round(gap_mean, 2),
                "per_image_gap_ci95": [round(x, 2) for x in gap_ci],
                "center_realized_4d_l2": round(float(np.mean(realized_l2_acc[ck])), 4),
                "scale_realized_4d_l2": round(float(np.mean(realized_l2_acc[sk])), 4),
            }
            rows_iou.append(row_d)
            print(
                f"  Delta_IoU={d:.2f} (real C={row_d['center_realized_delta_iou']:.4f}, S={row_d['scale_realized_delta_iou']:.4f}): "
                f"Center={c_m50:.2f}% ({row_d['center_drop_pp_pooled']:+.2f} pp) vs "
                f"Scale={s_m50:.2f}% ({row_d['scale_drop_pp_pooled']:+.2f} pp) | "
                f"Pooled gap={row_d['pooled_gap_scale_minus_center_pp']:+.2f} pp | "
                f"Per-img gap={gap_mean:+.2f} pp [{gap_ci[0]:+.2f}, {gap_ci[1]:+.2f}]"
            )

        iou_ext_summary = {
            "n_samples": n_iou,
            "clean_mAP@50": round(clean_m50, 2),
            "clean_mAP@50:95": round(clean_m95, 2),
            "sweep": rows_iou,
        }

    summary = {
        "experiment": "Task 12: Round-4 Upgrades (Published/Objective-Matched Baselines, Per-Image Regression CSV, Extended IoU-Drop Sweep)",
        "model": chosen_model,
        "n_sweep": n_sweep,
        "clean_sweep": {
            "mAP@50": round(float(clean_eval["mAP@50"]), 2),
            "mAP@50:95": round(float(clean_eval["mAP@50:95"]), 2),
        },
        "published_and_objective_matched_sweep_t20": published_sweep,
        "regression_csv_path": str(reg_csv_path),
        "regression_csv_rows": len(regression_csv_rows),
        "extended_iou_matched_sweep_n4500": iou_ext_summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"round4_upgrades_{model_key.lower()}.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved {out_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 12 Round-4 Upgrades on GPU")
    parser.add_argument("--model", type=str, default="r18", choices=["r18", "r50"])
    parser.add_argument("--folder_image", type=str, required=True)
    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--n_sweep", type=int, default=500)
    parser.add_argument("--n_iou", type=int, default=4500)
    parser.add_argument("--batch_size_pgd", type=int, default=16)
    parser.add_argument("--batch_size_iou", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="outputs/summary_json")
    parser.add_argument("--raw_csv_dir", type=str, default="outputs/raw_csv")
    parser.add_argument("--skip_module_c", action="store_true")
    args = parser.parse_args()
    run_task12(
        model_key=args.model,
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        n_sweep=args.n_sweep,
        n_iou=args.n_iou,
        batch_size_pgd=args.batch_size_pgd,
        batch_size_iou=args.batch_size_iou,
        output_dir=Path(args.output_dir),
        raw_csv_dir=Path(args.raw_csv_dir),
        skip_module_c=args.skip_module_c,
    )


if __name__ == "__main__":
    main()
