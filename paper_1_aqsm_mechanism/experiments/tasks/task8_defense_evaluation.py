# -*- coding: utf-8 -*-
"""
Module: paper_1_aqsm_mechanism.experiments.tasks.task8_defense_evaluation
Mục đích: CLI điều phối Task 8 - Đánh giá cơ chế phòng thủ Encoder Selection Monitor (ESM)
và Calibrated Guardrail trên tập COCO val2017 -> Phục vụ Table 11 & Figure 9:
  1. Hiệu chuẩn FPR danh định 5.0% trên N_cal ảnh sạch đầu tiên (Zero Data Leakage).
  2. Đo đạc tỷ lệ phát hiện (TPR @ 5% FPR) trước AQSM, Query Vanishing, Task PGD.
  3. Đánh giá khả năng chống chịu tấn công thích ứng (White-box Adaptive PGD theo Carlini-Tramèr).
  4. Xuất summary JSON và raw CSV phục vụ kiểm toán và vẽ biểu đồ trong bài báo.
"""

import gc
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.adaptive_calibrator import AdaptiveAttackCalibrator
from paper_1_aqsm_mechanism.core.adv_cache import load_cached_adv_images
from paper_1_aqsm_mechanism.core.coco_gt import (
    compute_per_image_coco_aps,
    evaluate_coco_predictions,
    postprocess_rtdetr_predictions,
)
from paper_1_aqsm_mechanism.core.dataset_loader import (
    FlexibleCOCODataset,
    load_disjoint_clean_calibration_proxy,
)
from paper_1_aqsm_mechanism.core.defense_engine import (
    ActiveBoxCountMonitor,
    EncoderMemoryMonitor,
    EncoderSelectionMonitor,
    SingleFeatureMonitor,
    SpatialConsistencyMonitor,
    evaluate_defense_cohort,
)
from paper_1_aqsm_mechanism.core.hardening_prototype import (
    evaluate_sqa_empirical_ablation,
    evaluate_sqa_hardening,
    save_hardening_results,
)
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.experiments.audit_logger import ExperimentAuditLogger
from paper_1_aqsm_mechanism.experiments.config import (
    MODEL_NAME,
    RANDOM_SEED,
    configure_cpu_threads,
    detect_hardware_environment,
    get_device,
    get_disjoint_cal_size,
    get_epsilon_l_inf,
    get_img_size,
    get_pgd_num_steps,
    get_pgd_step_size,
    get_summary_json_dir,
    resolve_model_name,
    update_experiment_paths,
)
from paper_1_aqsm_mechanism.utils.cli import create_base_parser
from paper_1_aqsm_mechanism.utils.io_helpers import save_json


def _evaluate_unified_attack_failure_flags(
    clean_top_confs: np.ndarray,
    adv_top_confs: np.ndarray,
    clean_ap50_vec: Optional[np.ndarray] = None,
    adv_ap50_vec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Định nghĩa thống nhất tiêu chuẩn đòn tấn công còn hiệu lực trên từng ảnh (per-image failure)
    áp dụng đồng bộ cho MỌI bộ giám sát (ESM, SCM, BCM, EMM, Ensemble):
      1. `conf_suppressed_flags` (tiêu chí dìm độ tự tin): max_q p_adv < 0.35 hoặc < 0.5 * max_q p_clean.
      2. `ap_collapsed_flags` (tiêu chí sụt giảm phát hiện có kiểm chứng IoU):
         - Với ảnh có nhãn GT hợp lệ: AP@50_adv < 0.5 * AP@50_clean (nếu AP@50_clean > 0),
           hoặc giữ AP@50_adv == 0 kèm conf_suppressed_flags (nếu AP@50_clean == 0).
         - Với ảnh không có GT: fallback sang `conf_suppressed_flags`.
    """
    n_b = len(adv_top_confs)
    conf_flags = (adv_top_confs < 0.35) | (adv_top_confs < clean_top_confs * 0.5)
    if clean_ap50_vec is None or adv_ap50_vec is None or len(clean_ap50_vec) != n_b or len(adv_ap50_vec) != n_b:
        return conf_flags.astype(bool), conf_flags.astype(bool)

    ap_flags = np.zeros(n_b, dtype=bool)
    for i in range(n_b):
        c_ap = clean_ap50_vec[i]
        a_ap = adv_ap50_vec[i]
        if np.isfinite(c_ap) and np.isfinite(a_ap):
            if c_ap > 1e-4:
                ap_flags[i] = bool(a_ap < 0.5 * c_ap)
            else:
                ap_flags[i] = bool(a_ap <= 1e-4 and conf_flags[i])
        else:
            ap_flags[i] = bool(conf_flags[i])
    return conf_flags.astype(bool), ap_flags


def _compute_scm_differentiable_penalty(
    init_ref_boxes: torch.Tensor,
    pred_boxes: torch.Tensor,
    disp_bounds: Tuple[float, float],
    drift_bounds: Tuple[float, float],
) -> torch.Tensor:
    """Tính hàm phạt khả vi giữ spatial dispersion và reference drift trong biên ảnh sạch đã hiệu chuẩn."""
    ref_sig = (
        torch.sigmoid(init_ref_boxes)
        if (init_ref_boxes.max() > 1.5 or init_ref_boxes.min() < -0.5)
        else torch.clamp(init_ref_boxes, 0.0, 1.0)
    )
    pred_sig = (
        torch.sigmoid(pred_boxes)
        if (pred_boxes.max() > 1.5 or pred_boxes.min() < -0.5)
        else torch.clamp(pred_boxes, 0.0, 1.0)
    )
    mean_center = ref_sig[..., :2].mean(dim=1, keepdim=True)
    disp = torch.sqrt(torch.sum((ref_sig[..., :2] - mean_center) ** 2, dim=-1) + 1e-8).mean(dim=1)
    drift = torch.sqrt(torch.sum((pred_sig[..., :2] - ref_sig[..., :2]) ** 2, dim=-1) + 1e-8).mean(dim=1)

    d_lo, d_hi = disp_bounds
    r_lo, r_hi = drift_bounds
    pen_disp = F.relu(d_lo - disp) + F.relu(disp - d_hi)
    pen_drift = F.relu(r_lo - drift) + F.relu(drift - r_hi)
    return ((pen_disp / max(abs(d_hi - d_lo), 1e-3)) ** 2 + (pen_drift / max(abs(r_hi - r_lo), 1e-3)) ** 2).mean()


def run_adaptive_monitor_suite_test(
    wrapper: RTDETRModelWrapper,
    clean_imgs: Any,
    target_mode: str,
    esm_monitor: Optional[EncoderSelectionMonitor] = None,
    scm_monitor: Optional[SpatialConsistencyMonitor] = None,
    box_monitor: Optional[ActiveBoxCountMonitor] = None,
    emm_monitor: Optional[EncoderMemoryMonitor] = None,
    n_samples: int = 50,
    lambdas: Sequence[float] = (0.5, 1.0, 2.0),
    batch_size: int = 4,
    gt_list: Optional[List[Dict[str, Any]]] = None,
    hf_labels: Optional[List[Dict[str, torch.Tensor]]] = None,
    steps: Optional[int] = None,
    eps: Optional[float] = None,
    alpha: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Thực nghiệm White-Box Adaptive Evasion thực thụ nhắm vào:
      - target_mode == 'scm': Né tránh SpatialConsistencyMonitor.
      - target_mode == 'bcm': Né tránh ActiveBoxCountMonitor (soft-clamping cardinality penalty).
      - target_mode == 'emm': Né tránh EncoderMemoryMonitor (tỷ số chuẩn L2 đa tầng & spatial roughness).
      - target_mode == 'ensemble': Né tránh đồng thời các kênh đã gắn.
    """
    model = wrapper.model
    device = wrapper.device
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"
    n_q_model = max(1, int(getattr(wrapper, "num_queries", 300) or 300))
    n_eval = min(n_samples, len(clean_imgs))
    n_steps = int(steps) if steps is not None else int(get_pgd_num_steps())
    eps_val = float(eps) if eps is not None else float(get_epsilon_l_inf())
    step_alpha = float(alpha) if alpha is not None else float(get_pgd_step_size())

    # Chuẩn bị ngưỡng hiệu chuẩn từ chính các monitor đã fit
    target_drop = float(getattr(esm_monitor, "cal_dropoff_median", 35.0)) if esm_monitor else 35.0
    target_margin = float(getattr(esm_monitor, "cal_margin_median", 0.05)) if esm_monitor else 0.05
    disp_bounds = (
        (float(scm_monitor.disp_mon.lower_thresh), float(scm_monitor.disp_mon.upper_thresh))
        if scm_monitor is not None and scm_monitor.is_fitted
        else (0.15, 0.35)
    )
    drift_bounds = (
        (float(scm_monitor.drift_mon.lower_thresh), float(scm_monitor.drift_mon.upper_thresh))
        if scm_monitor is not None and scm_monitor.is_fitted
        else (0.005, 0.08)
    )
    if box_monitor is not None and box_monitor.is_fitted:
        bcm_low = float(box_monitor.twosided_monitor.lower_thresh)
        bcm_high = float(box_monitor.twosided_monitor.upper_thresh)
        bcm_target = float(np.median(box_monitor.cal_counts)) if box_monitor.cal_counts.size > 0 else 8.0
    else:
        bcm_low, bcm_high, bcm_target = 2.0, 20.0, 8.0
    emm_ratio_bounds = emm_monitor.cal_ratio_bounds if (emm_monitor is not None and emm_monitor.is_fitted) else (0.5, 2.0)
    emm_rough_bounds = emm_monitor.cal_rough_bounds if (emm_monitor is not None and emm_monitor.is_fitted) else (0.1, 1.5)

    results: Dict[str, Any] = {}
    print(f"\n[Adaptive {target_mode.upper()} Evasion] Đánh giá trên N={n_eval} ảnh (batch_size={batch_size}, steps={n_steps})...")

    clean_ap50_slice: Optional[np.ndarray] = None
    if gt_list is not None and n_eval > 0:
        clean_slice_preds: List[Dict[str, Any]] = []
        with torch.no_grad():
            for c_s in range(0, n_eval, batch_size):
                c_e = min(n_eval, c_s + batch_size)
                cb = clean_imgs[c_s:c_e]
                if hasattr(cb, "to"):
                    cb = cb.to(device)
                co = model(cb)
                clean_slice_preds.extend(postprocess_rtdetr_predictions(co.logits, co.pred_boxes, mode=pp_mode))
        clean_ap50_slice, _ = compute_per_image_coco_aps(clean_slice_preds, list(gt_list[:n_eval]))

    for lam in lambdas:
        all_detected: List[int] = []
        all_clean_top_confs: List[float] = []
        all_adv_top_confs: List[float] = []
        adaptive_preds_eval: List[Dict[str, Any]] = []
        active_box_counts: List[float] = []
        t_start = time.time()

        for b_start in range(0, n_eval, batch_size):
            b_end = min(n_eval, b_start + batch_size)
            sub_clean = clean_imgs[b_start:b_end]
            if hasattr(sub_clean, "to"):
                sub_clean = sub_clean.to(device)

            with torch.no_grad():
                clean_ref_out = model(sub_clean)
                c_probs = torch.sigmoid(clean_ref_out.logits) if is_sigmoid else torch.softmax(clean_ref_out.logits, dim=-1)[..., :-1]
                clean_max_p, _ = c_probs.max(dim=-1)
                clean_top_confs = clean_max_p.max(dim=-1).values.cpu().numpy()
                k_fg = min(15, clean_max_p.shape[1])
                clean_top_idx = torch.topk(clean_max_p, k=k_fg, dim=-1).indices  # [B, k_fg]
                has_enc_c = hasattr(clean_ref_out, "enc_outputs_class") and clean_ref_out.enc_outputs_class is not None
                clean_enc_p = (
                    torch.sigmoid(clean_ref_out.enc_outputs_class).max(dim=-1).values
                    if has_enc_c
                    else clean_max_p
                )
                clean_enc_top_idx = torch.topk(clean_enc_p, k=min(15, clean_enc_p.shape[1]), dim=-1).indices

            sub_hf = None
            if hf_labels is not None:
                sub_hf = [
                    {
                        "class_labels": hf_labels[idx]["class_labels"].to(device),
                        "boxes": hf_labels[idx]["boxes"].to(device),
                    }
                    for idx in range(b_start, b_end)
                    if idx < len(hf_labels) and len(hf_labels[idx]["boxes"]) > 0
                ]
                if len(sub_hf) != (b_end - b_start):
                    sub_hf = None

            adv = sub_clean.clone().detach()
            for _ in range(n_steps):
                adv_var = adv.clone().detach().requires_grad_(True)
                mask = torch.ones((adv_var.shape[0], adv_var.shape[2], adv_var.shape[3]), device=device, dtype=torch.long)
                if sub_hf is not None and target_mode == "bcm":
                    out = model(pixel_values=adv_var, pixel_mask=mask, labels=sub_hf, return_dict=True)
                else:
                    out = model(pixel_values=adv_var, pixel_mask=mask, return_dict=True)

                dec_probs = torch.sigmoid(out.logits) if is_sigmoid else torch.softmax(out.logits, dim=-1)[..., :-1]
                dec_max_p, _ = dec_probs.max(dim=-1)  # [B, N_q]

                # 1. Task failure loss (giữ phá hủy object thật)
                if sub_hf is not None and getattr(out, "loss", None) is not None and target_mode == "bcm":
                    task_loss = -out.loss  # maximize detection loss via gradient descent step (-alpha * grad)
                    # Wait: step below is adv = adv - step_alpha * grad_sign, so minimize (-loss) maximizes Task loss!
                else:
                    # Dìm các clean foreground slots đã biết ở cả encoder và decoder
                    sel_dec = torch.gather(dec_max_p, 1, clean_top_idx)
                    task_loss = (sel_dec ** 2).mean()
                    if hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None:
                        enc_max_p = torch.sigmoid(out.enc_outputs_class).max(dim=-1).values
                        sel_enc = torch.gather(enc_max_p, 1, clean_enc_top_idx)
                        task_loss = task_loss + (sel_enc ** 2).mean()

                # 2. Evasion loss tương ứng theo target_mode
                evasion_loss = torch.zeros((), device=device)

                if target_mode in ("esm", "ensemble") and esm_monitor is not None:
                    has_enc = hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None
                    enc_logits = out.enc_outputs_class if has_enc else out.logits
                    probs_e = torch.sigmoid(enc_logits) if (has_enc or is_sigmoid) else torch.softmax(enc_logits, dim=-1)[..., :-1]
                    max_p_e, _ = probs_e.max(dim=-1)
                    k_nq_eff = min(n_q_model, max_p_e.shape[1])
                    topk_vals, _ = torch.topk(max_p_e, k=k_nq_eff, dim=-1)
                    diff_drop = (topk_vals[:, 0] + 1e-4) / (topk_vals[:, -1] + 1e-4)
                    top_mean = topk_vals.mean(dim=-1)
                    bg_cnt = max_p_e.shape[1] - k_nq_eff
                    bg_mean = (max_p_e.sum(dim=-1) - topk_vals.sum(dim=-1)) / float(bg_cnt) if bg_cnt > 0 else torch.zeros_like(top_mean)
                    diff_marg = top_mean - bg_mean
                    evasion_loss = evasion_loss + F.mse_loss(diff_drop, torch.full_like(diff_drop, target_drop)) + 10.0 * F.mse_loss(diff_marg, torch.full_like(diff_marg, target_margin))

                if target_mode in ("scm", "ensemble"):
                    ref_b = out.init_reference_points if (hasattr(out, "init_reference_points") and out.init_reference_points is not None) else out.pred_boxes
                    evasion_loss = evasion_loss + _compute_scm_differentiable_penalty(ref_b, out.pred_boxes, disp_bounds, drift_bounds)

                if target_mode in ("bcm", "ensemble"):
                    # Soft cardinality penalty kẹp số active boxes quanh sạch trong [bcm_low, bcm_high]
                    soft_cnt = torch.sigmoid(25.0 * (dec_max_p - 0.35)).sum(dim=-1)
                    pen_lo = F.relu((bcm_low + 0.5) - soft_cnt)
                    pen_hi = F.relu(soft_cnt - (bcm_high - 0.5))
                    pen_mid = ((soft_cnt - bcm_target) / max(bcm_high - bcm_low, 2.0)) ** 2
                    evasion_loss = evasion_loss + (pen_lo ** 2 + pen_hi ** 2 + 0.25 * pen_mid).mean()

                if target_mode in ("emm", "ensemble") and emm_monitor is not None:
                    enc_h = getattr(out, "encoder_last_hidden_state", None)
                    if enc_h is not None:
                        r_t, g_t = EncoderMemoryMonitor.extract_features_torch(enc_h)
                        r_lo, r_hi = emm_ratio_bounds
                        g_lo, g_hi = emm_rough_bounds
                        p_r = F.relu(r_lo - r_t) + F.relu(r_t - r_hi)
                        p_g = F.relu(g_lo - g_t) + F.relu(g_t - g_hi)
                        evasion_loss = evasion_loss + (
                            (p_r / max(abs(r_hi - r_lo), 1e-3)) ** 2
                            + (p_g / max(abs(g_hi - g_lo), 1e-3)) ** 2
                        ).mean()

                total_loss = task_loss + float(lam) * evasion_loss

                model.zero_grad()
                if adv_var.grad is not None:
                    adv_var.grad.zero_()
                total_loss.backward()

                with torch.no_grad():
                    grad_sign = adv_var.grad.sign() if adv_var.grad is not None else torch.zeros_like(adv_var)
                    adv = adv - step_alpha * grad_sign
                    delta = torch.clamp(adv - sub_clean, min=-eps_val, max=eps_val)
                    adv = torch.clamp(sub_clean + delta, min=0.0, max=1.0).detach()

            with torch.no_grad():
                final_out = model(adv)
                b_len = adv.shape[0]
                det_flags = np.zeros(b_len, dtype=bool)
                if target_mode in ("esm", "ensemble") and esm_monitor is not None:
                    f_lgt = final_out.enc_outputs_class if (hasattr(final_out, "enc_outputs_class") and final_out.enc_outputs_class is not None) else final_out.logits
                    det_flags |= (esm_monitor.predict(f_lgt.cpu()) == 1)
                if target_mode in ("scm", "ensemble") and scm_monitor is not None:
                    f_ref = final_out.init_reference_points if (hasattr(final_out, "init_reference_points") and final_out.init_reference_points is not None) else final_out.pred_boxes
                    det_flags |= (scm_monitor.predict(f_ref.cpu(), final_out.pred_boxes.cpu()) == 1)
                if target_mode in ("bcm", "ensemble") and box_monitor is not None:
                    b_cnts = box_monitor.count_active_boxes(final_out.logits.cpu())
                    active_box_counts.extend(b_cnts.tolist())
                    det_flags |= (box_monitor.twosided_monitor.predict(b_cnts) == 1)
                if target_mode in ("emm", "ensemble") and emm_monitor is not None:
                    f_enc_h = getattr(final_out, "encoder_last_hidden_state", None)
                    if f_enc_h is not None:
                        f_enc_cpu = [t.cpu() for t in f_enc_h] if isinstance(f_enc_h, (list, tuple)) else f_enc_h.cpu()
                        det_flags |= (emm_monitor.predict(f_enc_cpu) == 1)

                if gt_list is not None:
                    adaptive_preds_eval.extend(
                        postprocess_rtdetr_predictions(final_out.logits, final_out.pred_boxes, mode=pp_mode)
                    )

                adv_p = torch.sigmoid(final_out.logits) if is_sigmoid else torch.softmax(final_out.logits, dim=-1)[..., :-1]
                adv_max_p, _ = adv_p.max(dim=-1)
                adv_top_confs = adv_max_p.max(dim=-1).values.cpu().numpy()

                all_detected.extend(det_flags.astype(int).tolist())
                all_clean_top_confs.extend(clean_top_confs.tolist())
                all_adv_top_confs.extend(adv_top_confs.tolist())

            del adv, sub_clean
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        det_arr = np.asarray(all_detected, dtype=bool)
        adv_ap50_slice: Optional[np.ndarray] = None
        post_map50 = None
        if gt_list is not None and adaptive_preds_eval:
            sub_gt_eval = list(gt_list[:len(adaptive_preds_eval)])
            ev_map = evaluate_coco_predictions(adaptive_preds_eval, sub_gt_eval)
            post_map50 = round(float(ev_map.get("mAP@50", 0.0)), 2)
            adv_ap50_slice, _ = compute_per_image_coco_aps(adaptive_preds_eval, sub_gt_eval)

        conf_eff_flags, ap_eff_flags = _evaluate_unified_attack_failure_flags(
            np.asarray(all_clean_top_confs, dtype=np.float64),
            np.asarray(all_adv_top_confs, dtype=np.float64),
            clean_ap50_vec=clean_ap50_slice,
            adv_ap50_vec=adv_ap50_slice,
        )
        tpr_det = float(np.mean(det_arr)) * 100.0 if det_arr.size > 0 else 0.0
        raw_bypass = 100.0 - tpr_det
        eff_rate = float(np.mean(ap_eff_flags)) * 100.0 if ap_eff_flags.size > 0 else 0.0
        joint_rate = float(np.mean((~det_arr) & ap_eff_flags)) * 100.0 if det_arr.size > 0 else 0.0
        cond_conf_rate = float(np.mean((~det_arr) & conf_eff_flags)) * 100.0 if det_arr.size > 0 else 0.0

        elapsed = time.time() - t_start
        rec_l: Dict[str, Any] = {
            "evasion_weight_lambda": float(lam),
            "target_monitor": target_mode,
            "n_evaluated_samples": int(n_eval),
            "detected_tpr_pct": round(tpr_det, 2),
            "raw_monitor_bypass_pct": round(raw_bypass, 2),
            "attack_effective_rate_pct": round(eff_rate, 2),
            "joint_evasion_success_pct": round(joint_rate, 2),
            "conditioned_evasion_success_pct": round(cond_conf_rate, 2),
            "post_attack_map50_pct": post_map50,
            "elapsed_seconds": round(elapsed, 2),
        }
        if active_box_counts:
            rec_l["mean_active_boxes"] = round(float(np.mean(active_box_counts)), 2)
        results[f"lambda_{lam}"] = rec_l
        m_str = f" | Post-mAP@50={post_map50:.2f}%" if post_map50 is not None else ""
        print(
            f"   + [{target_mode.upper()}] lam={lam}: TPR={tpr_det:.1f}% | Bypass={raw_bypass:.1f}% | Joint={joint_rate:.1f}%{m_str} ({elapsed:.1f}s)"
        )

    return results


def run_adaptive_evasion_test(
    wrapper: RTDETRModelWrapper,
    clean_imgs: Any,
    esm_monitor: EncoderSelectionMonitor,
    n_samples: int = 15,
    lambdas: List[float] = [0.2, 0.5, 1.0, 2.0],
    batch_size: int = 4,
    gt_list: Optional[List[Dict[str, Any]]] = None,
    steps: Optional[int] = None,
    eps: Optional[float] = None,
    alpha: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Thực nghiệm tấn công thích ứng White-Box Adaptive PGD (Carlini-Tramèr):
    Kẻ tấn công vừa dìm detection mAP vừa tối ưu để né tránh ngưỡng phát hiện của ESM.
    Hỗ trợ xử lý theo lô (mini-batching) chống tràn VRAM khi chạy quy mô lớn (lên tới 1,000 ảnh).

    Đặc biệt điều kiện hóa Evasion Success (Conditioned Evasion Success):
    Một mẫu chỉ được coi là Né tránh Thành công Thực sự (True Evasion) khi và chỉ khi:
    1. Vượt qua bộ giám sát ESM (anomaly_score < threshold, tức detected = 0).
    2. ĐỒNG THỜI đánh sập thành công khả năng phát hiện của detector (confidence dìm sâu hoặc mAP sụp đổ).
    Nếu chỉ né được monitor mà không làm sụp detector thì attack thất bại!
    """
    model = wrapper.model
    device = wrapper.device
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"
    n_q_model = max(1, int(getattr(wrapper, "num_queries", 300) or 300))
    n_eval = min(n_samples, len(clean_imgs))
    target_drop = float(getattr(esm_monitor, "cal_dropoff_median", 35.0))
    target_margin = float(getattr(esm_monitor, "cal_margin_median", 0.05))
    n_steps = int(steps) if steps is not None else int(get_pgd_num_steps())
    eps_val = float(eps) if eps is not None else float(get_epsilon_l_inf())
    step_alpha = float(alpha) if alpha is not None else float(get_pgd_step_size())

    results = {}
    print(f"\n[Adaptive Evasion] Đang đánh giá tấn công thích ứng né tránh ESM trên N={n_eval} ảnh (batch_size={batch_size}, steps={n_steps})...")

    clean_ap50_slice: Optional[np.ndarray] = None
    if gt_list is not None and n_eval > 0:
        clean_slice_preds: List[Dict[str, Any]] = []
        with torch.no_grad():
            for c_s in range(0, n_eval, batch_size):
                c_e = min(n_eval, c_s + batch_size)
                cb = clean_imgs[c_s:c_e]
                if hasattr(cb, "to"):
                    cb = cb.to(device)
                co = model(cb)
                clean_slice_preds.extend(postprocess_rtdetr_predictions(co.logits, co.pred_boxes, mode=pp_mode))
        clean_ap50_slice, _ = compute_per_image_coco_aps(clean_slice_preds, list(gt_list[:n_eval]))

    for lam in lambdas:
        all_monitor_preds = []
        all_clean_top_confs = []
        all_adv_top_confs = []
        adaptive_preds_eval = []
        t_start = time.time()
        for b_start in range(0, n_eval, batch_size):
            b_end = min(n_eval, b_start + batch_size)
            sub_clean = clean_imgs[b_start:b_end]
            if hasattr(sub_clean, "to"):
                sub_clean = sub_clean.to(device)

            # Tính điểm tự tin tối đa trên ảnh sạch làm mốc so sánh
            with torch.no_grad():
                clean_ref_out = model(sub_clean)
                clean_ref_probs = torch.sigmoid(clean_ref_out.logits) if is_sigmoid else torch.softmax(clean_ref_out.logits, dim=-1)[..., :-1]
                clean_max_p, _ = clean_ref_probs.max(dim=-1)
                clean_top_confs = clean_max_p.max(dim=-1).values.cpu().numpy()  # [B]

            adv = sub_clean.clone().detach()

            # Chu trình PGD chuẩn hóa theo cấu hình
            for _ in range(n_steps):
                adv_var = adv.clone().detach().requires_grad_(True)
                mask = torch.ones((adv_var.shape[0], adv_var.shape[2], adv_var.shape[3]), device=device, dtype=torch.long)
                out = model(pixel_values=adv_var, pixel_mask=mask)
                has_enc = hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None
                enc_logits = out.enc_outputs_class if has_enc else out.logits
                probs = torch.sigmoid(enc_logits) if (has_enc or is_sigmoid) else torch.softmax(enc_logits, dim=-1)[..., :-1]
                max_probs, _ = probs.max(dim=-1)

                # Task Loss (Dìm điểm các query có xác suất cao)
                k = min(15, max_probs.shape[1])
                top_probs, _ = torch.topk(max_probs, k=k, dim=-1)
                task_loss = (top_probs ** 2).mean()

                # Evasion Loss (Né tránh đồng thời cả Dropoff và Selection Mean Margin khớp 100% với ESM)
                n_cand = max_probs.shape[1]
                k_nq_eff = min(n_q_model, n_cand)
                topk_vals, _ = torch.topk(max_probs, k=k_nq_eff, dim=-1)
                top1_val = topk_vals[:, 0]
                top_nq_val = topk_vals[:, -1]
                top_mean = topk_vals.mean(dim=-1)
                bg_cnt = n_cand - k_nq_eff
                bg_mean = (max_probs.sum(dim=-1) - topk_vals.sum(dim=-1)) / float(bg_cnt) if bg_cnt > 0 else torch.zeros_like(top_mean)

                diff_dropoff = (top1_val + 1e-4) / (top_nq_val + 1e-4)
                diff_margin = top_mean - bg_mean

                loss_drop = F.mse_loss(diff_dropoff, torch.full_like(diff_dropoff, target_drop))
                loss_margin = F.mse_loss(diff_margin, torch.full_like(diff_margin, target_margin))
                evasion_loss = loss_drop + 10.0 * loss_margin

                total_loss = task_loss + lam * evasion_loss

                model.zero_grad()
                if adv_var.grad is not None:
                    adv_var.grad.zero_()
                total_loss.backward()

                with torch.no_grad():
                    grad_sign = adv_var.grad.sign() if adv_var.grad is not None else torch.zeros_like(adv_var)
                    adv = adv - step_alpha * grad_sign
                    delta = torch.clamp(adv - sub_clean, min=-eps_val, max=eps_val)
                    adv = torch.clamp(sub_clean + delta, min=0.0, max=1.0).detach()

            with torch.no_grad():
                final_out = model(adv)
                final_logits = final_out.enc_outputs_class if hasattr(final_out, "enc_outputs_class") and final_out.enc_outputs_class is not None else final_out.logits
                preds = esm_monitor.predict(final_logits.cpu())
                all_monitor_preds.extend(preds)

                if gt_list is not None:
                    adaptive_preds_eval.extend(
                        postprocess_rtdetr_predictions(final_out.logits, final_out.pred_boxes, mode=pp_mode)
                    )

                # Đo đạc tính hiệu quả của đòn tấn công thống nhất (cả tiêu chí Confidence và IoU-verified AP@50)
                adv_final_probs = torch.sigmoid(final_out.logits) if is_sigmoid else torch.softmax(final_out.logits, dim=-1)[..., :-1]
                adv_max_p, _ = adv_final_probs.max(dim=-1)
                adv_top_confs = adv_max_p.max(dim=-1).values.cpu().numpy()

                all_clean_top_confs.extend(clean_top_confs.tolist())
                all_adv_top_confs.extend(adv_top_confs.tolist())

            del adv, sub_clean
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        det_arr = np.asarray(all_monitor_preds, dtype=bool)
        adv_ap50_slice: Optional[np.ndarray] = None
        post_map50 = None
        if gt_list is not None and len(adaptive_preds_eval) > 0:
            sub_gt_eval = list(gt_list[:len(adaptive_preds_eval)])
            ev_map = evaluate_coco_predictions(adaptive_preds_eval, sub_gt_eval)
            post_map50 = round(float(ev_map.get("mAP@50", 0.0)), 2)
            adv_ap50_slice, _ = compute_per_image_coco_aps(adaptive_preds_eval, sub_gt_eval)

        conf_eff_flags, ap_eff_flags = _evaluate_unified_attack_failure_flags(
            np.asarray(all_clean_top_confs, dtype=np.float64),
            np.asarray(all_adv_top_confs, dtype=np.float64),
            clean_ap50_vec=clean_ap50_slice,
            adv_ap50_vec=adv_ap50_slice,
        )
        tpr_evade = float(np.mean(det_arr)) * 100.0 if det_arr.size > 0 else 0.0
        raw_bypass = 100.0 - tpr_evade
        eff_rate = float(np.mean(ap_eff_flags)) * 100.0 if ap_eff_flags.size > 0 else 0.0
        cond_evade = float(np.mean((~det_arr) & conf_eff_flags)) * 100.0 if det_arr.size > 0 else 0.0
        joint_evade = float(np.mean((~det_arr) & ap_eff_flags)) * 100.0 if det_arr.size > 0 else 0.0

        elapsed = time.time() - t_start
        results[f"lambda_{lam}"] = {
            "evasion_weight_lambda": lam,
            "n_evaluated_samples": n_eval,
            "detected_tpr_pct": round(tpr_evade, 2),
            "evasion_success_pct": round(cond_evade, 2),
            "raw_monitor_bypass_pct": round(raw_bypass, 2),
            "attack_effective_rate_pct": round(eff_rate, 2),
            "conditioned_evasion_success_pct": round(cond_evade, 2),
            "joint_evasion_success_pct": round(joint_evade, 2),
            "post_attack_map50_pct": post_map50,
            "elapsed_seconds": round(elapsed, 2),
        }
        map_str = f" | Post-mAP@50 = {post_map50:.2f}%" if post_map50 is not None else ""
        print(f"   + Lambda = {lam:3.1f} (N={n_eval}) | Detected TPR = {tpr_evade:5.1f}% | Raw Bypass = {raw_bypass:5.1f}% | Joint Evasion = {joint_evade:5.1f}%{map_str} ({elapsed:.1f}s)")

    return results

def _compute_wilson_95ci_pct(k_success: int, n_total: int, z: float = 1.959963984540054) -> List[float]:
    """Tính khoảng tin cậy Wilson 95% CI cho tỷ lệ phần trăm [0, 100]."""
    if n_total <= 0:
        return [0.0, 0.0]
    p = float(k_success) / float(n_total)
    n = float(n_total)
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return [round(float(lo), 2), round(float(hi), 2)]


def compute_repeated_calibration_stability(
    clean_dropoffs: np.ndarray,
    clean_margins: np.ndarray,
    adv_aqsm_dropoffs: Optional[np.ndarray],
    adv_aqsm_margins: Optional[np.ndarray],
    n_cal: int,
    target_fpr: float = 0.05,
    n_splits: int = 20,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Đo phương sai ngưỡng và FPR/TPR của ESM qua nhiều lần chia ngẫu nhiên N_cal vs N_test."""
    n_total = len(clean_dropoffs)
    if n_total < 4 or n_cal < 2 or n_cal >= n_total:
        return {"n_splits": 0, "status": "insufficient_samples"}

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_adv = len(adv_aqsm_dropoffs) if adv_aqsm_dropoffs is not None else 0
    adv_offset = n_total - n_adv

    fprs: List[float] = []
    tprs: List[float] = []
    thresh_vals: List[float] = []

    for _ in range(max(1, int(n_splits))):
        perm = rng.permutation(n_total)
        cal_idx = perm[:n_cal]
        eval_idx = perm[n_cal:]

        d_mon = SingleFeatureMonitor(target_fpr=target_fpr)
        m_mon = SingleFeatureMonitor(target_fpr=target_fpr)
        d_mon.fit(clean_dropoffs[cal_idx])
        m_mon.fit(clean_margins[cal_idx])

        cal_scores = np.maximum(d_mon.score(clean_dropoffs[cal_idx]), m_mon.score(clean_margins[cal_idx]))
        thresh = float(np.percentile(cal_scores, (1.0 - target_fpr) * 100.0))
        thresh_vals.append(thresh)

        clean_eval_scores = np.maximum(d_mon.score(clean_dropoffs[eval_idx]), m_mon.score(clean_margins[eval_idx]))
        fprs.append(float(np.mean(clean_eval_scores >= thresh)) * 100.0)

        if adv_aqsm_dropoffs is not None and adv_aqsm_margins is not None and n_adv > 0:
            # Ưu tiên tập con adv nằm trong eval_idx (tránh rò rỉ dữ liệu với cal_idx)
            heldout_adv_local = [int(i - adv_offset) for i in eval_idx if i >= adv_offset]
            if not heldout_adv_local:
                heldout_adv_local = list(range(n_adv))
            adv_d = adv_aqsm_dropoffs[heldout_adv_local]
            adv_m = adv_aqsm_margins[heldout_adv_local]
            adv_scores = np.maximum(d_mon.score(adv_d), m_mon.score(adv_m))
            tprs.append(float(np.mean(adv_scores >= thresh)) * 100.0)

    mean_th = float(np.mean(thresh_vals)) if thresh_vals else 0.0
    std_th = float(np.std(thresh_vals, ddof=1)) if len(thresh_vals) > 1 else 0.0
    return {
        "n_splits": int(n_splits),
        "n_cal": int(n_cal),
        "clean_fpr_mean_pct": round(float(np.mean(fprs)), 2),
        "clean_fpr_std_pct": round(float(np.std(fprs, ddof=1)) if len(fprs) > 1 else 0.0, 2),
        "aqsm_tpr_mean_pct": round(float(np.mean(tprs)), 2) if tprs else None,
        "aqsm_tpr_std_pct": round(float(np.std(tprs, ddof=1)) if len(tprs) > 1 else 0.0, 2) if tprs else None,
        "fused_threshold_mean": round(mean_th, 4),
        "fused_threshold_cv": round(std_th / max(mean_th, 1e-6), 4),
    }


def run_defense_evaluation(
    wrapper: RTDETRModelWrapper,
    dataset: Any,
    cal_ratio: float = 0.3,
    target_fpr: float = 0.05,
    n_adaptive: int = 50,
    cache_dir: Optional[Path] = None,
    audit_logger: Any = None,
    run_sqa_ablation: bool = False,
    batch_size: int = 4,
    n_cal_disjoint: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Thực hiện đánh giá toàn diện cơ chế phòng thủ ESM/SCM/BCM/EMM & SQA:
      - Ưu tiên hiệu chuẩn ngưỡng FPR 5% trên tập ảnh sạch KHÔNG GIAO (`disjoint val2017 calibration pool`,
        mặc định `N_cal = 500` ảnh lấy từ phần còn lại của thư mục ảnh ngoài tập đánh giá) để đo TPR/FPR/mAP
        trên trọn vẹn `N` ảnh chính.
      - Tự động fallback sang chia tập nội bộ (`cal_ratio`) nếu thư mục chỉ có đúng tập ảnh nhỏ.
    """
    clean_imgs = dataset.tensors
    image_ids = dataset.image_ids
    n_actual = len(dataset)
    device = wrapper.device
    eff_n_cal_disjoint = int(n_cal_disjoint) if n_cal_disjoint is not None else int(get_disjoint_cal_size())

    print("\n==================================================================")
    print(" [Defense Evaluation Engine] Đánh giá Hệ thống Phòng thủ ESM & Guardrail")
    print(f" N={n_actual} ảnh COCO val2017 | Target FPR={target_fpr*100:.1f}%")
    print("==================================================================")

    # Nạp các tập mẫu đối kháng
    adv_dict = {}
    for atk in ["aqsm", "vanishing", "taskpgd"]:
        adv_imgs, _ = load_cached_adv_images(
            attack=atk,
            eps_num=16,
            n_eval=n_actual,
            clean_imgs=clean_imgs,
            expected_image_ids=image_ids,
            cache_dir=cache_dir,
            wrapper=wrapper,
            steps=get_pgd_num_steps(),
            hf_labels=getattr(dataset, "hf_labels", None),
        )
        adv_dict[atk] = adv_imgs

    bsz = max(1, int(batch_size))
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    n_q_model = int(getattr(wrapper, "num_queries", 300) or 300)

    # Ưu tiên nạp tập sạch hiệu chuẩn không giao từ thư mục ảnh val2017
    disjoint_cal_proxy = None
    disjoint_cal_ids: List[int] = []
    if hasattr(dataset, "folder_image") and dataset.folder_image is not None and eff_n_cal_disjoint > 0:
        disjoint_cal_proxy, disjoint_cal_ids = load_disjoint_clean_calibration_proxy(
            folder_image=dataset.folder_image,
            annotations_file=getattr(dataset, "annotations_file", None),
            excluded_image_ids=image_ids,
            max_cal_samples=eff_n_cal_disjoint,
            img_size=int(getattr(dataset, "img_size", get_img_size())),
            device=device,
            min_disjoint_samples=20,
        )

    n_total = n_actual
    if disjoint_cal_proxy is not None and len(disjoint_cal_proxy) >= 20:
        calibration_mode = "disjoint_val2017_pool"
        cal_source = disjoint_cal_proxy
        n_cal = len(disjoint_cal_proxy)
        eval_offset = 0
        n_test = n_actual
        print(f"[Defense Eval] Sử dụng tập sạch hiệu chuẩn KHÔNG GIAO từ val2017: N_cal={n_cal} | N_test={n_test} (toàn bộ cohort chính)!")
        try:
            AdaptiveAttackCalibrator(wrapper).fit(disjoint_cal_proxy, batch_size=bsz)
        except Exception:
            pass
    else:
        calibration_mode = "cohort_split_fallback"
        if n_total < 2:
            raise ValueError(f"Task 8 yêu cầu tối thiểu 2 ảnh để chia calibration/test, nhận được n_actual={n_total}")
        n_cal = min(1000, max(50, int(n_actual * cal_ratio)))
        if n_actual <= 100:
            n_cal = max(1, n_actual // 2)
        n_cal = min(n_cal, n_total - 1)
        eval_offset = n_cal
        n_test = n_total - n_cal
        cal_source = clean_imgs
        print(f"[Defense Eval] Không đủ ảnh ngoài cohort trong folder -> Fallback chia tập nội bộ: N_cal={n_cal} | N_test={n_test}.")

    # Trích xuất một lượt duy nhất toàn bộ đặc trưng cho ESM, SCM, BCM và EMM trên cal_source
    print(f"[Defense Eval] Trích xuất một lượt đặc trưng hiệu chuẩn trên {n_cal} ảnh sạch ({calibration_mode})...")
    cal_logits = []
    cal_refs = []
    cal_preds_b = []
    cal_dec_logits = []
    cal_enc_hidden = []
    with torch.no_grad():
        for i in range(0, n_cal, bsz):
            end_i = min(i + bsz, n_cal)
            b = cal_source[i : end_i]
            if hasattr(b, "to"):
                b = b.to(device)
            out = wrapper.model(b)
            lgt = out.enc_outputs_class if hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None else out.logits
            r = out.init_reference_points if hasattr(out, "init_reference_points") and out.init_reference_points is not None else out.pred_boxes
            cal_logits.append(lgt.cpu())
            cal_refs.append(r.cpu())
            cal_preds_b.append(out.pred_boxes.cpu())
            cal_dec_logits.append(out.logits.cpu())
            enc_h = getattr(out, "encoder_last_hidden_state", None)
            if enc_h is not None:
                cal_enc_hidden.append([t.cpu() for t in enc_h] if isinstance(enc_h, (list, tuple)) else enc_h.cpu())

    esm_fitted = EncoderSelectionMonitor(target_fpr=target_fpr, num_queries=n_q_model)
    esm_fitted.fit(cal_logits)

    print("\n[Defense Eval] Đánh giá Spatial-Consistency Monitor (SCM), Box-Count Watchdog & EncoderMemoryMonitor (EMM)...")
    scm = SpatialConsistencyMonitor(target_fpr=target_fpr)
    scm.fit(cal_refs, cal_preds_b)

    box_monitor = ActiveBoxCountMonitor(target_fpr=target_fpr, conf_threshold=0.35, is_sigmoid=is_sigmoid)
    box_monitor.fit(cal_dec_logits)

    emm_monitor = EncoderMemoryMonitor(target_fpr=target_fpr)
    if cal_enc_hidden:
        emm_monitor.fit(cal_enc_hidden)

    # Trích xuất đặc trưng calibration 1D rồi giải phóng ngay tensor lớn khỏi RAM (tránh OOM -9 ở N=4500)
    cal_dropoffs_chunks: List[np.ndarray] = []
    cal_margins_chunks: List[np.ndarray] = []
    for _cl in cal_logits:
        _cd, _cm = EncoderSelectionMonitor.extract_features_from_logits(_cl, num_queries=n_q_model)
        cal_dropoffs_chunks.append(np.asarray(_cd, dtype=np.float64))
        cal_margins_chunks.append(np.asarray(_cm, dtype=np.float64))
    del cal_logits, cal_refs, cal_preds_b, cal_dec_logits, cal_enc_hidden
    gc.collect()

    # Đánh giá ESM/SCM/Box/EMM trên Clean Test theo từng batch (Zero-OOM Streaming: <2GB RAM thay vì 56GB)
    print(f"[Defense Eval] Đánh giá FPR (Streaming) trên {n_test} ảnh sạch kiểm thử độc lập...")
    esm_clean_score_chunks: List[np.ndarray] = []
    scm_clean_score_chunks: List[np.ndarray] = []
    emm_clean_score_chunks: List[np.ndarray] = []
    test_clean_dropoffs_chunks: List[np.ndarray] = []
    test_clean_margins_chunks: List[np.ndarray] = []
    test_clean_dec_logits: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, n_test, bsz):
            start_idx = eval_offset + i
            end_idx = min(start_idx + bsz, eval_offset + n_test)
            b = clean_imgs[start_idx : end_idx]
            if hasattr(b, "to"):
                b = b.to(device)
            out = wrapper.model(b)
            lgt_cpu = (
                out.enc_outputs_class if hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None else out.logits
            ).detach().cpu()
            r_cpu = (
                out.init_reference_points if hasattr(out, "init_reference_points") and out.init_reference_points is not None else out.pred_boxes
            ).detach().cpu()
            pb_cpu = out.pred_boxes.detach().cpu()
            test_clean_dec_logits.append(out.logits.detach().cpu())

            esm_clean_score_chunks.append(np.asarray(esm_fitted.score(lgt_cpu), dtype=np.float64))
            _td, _tm = EncoderSelectionMonitor.extract_features_from_logits(lgt_cpu, num_queries=n_q_model)
            test_clean_dropoffs_chunks.append(np.asarray(_td, dtype=np.float64))
            test_clean_margins_chunks.append(np.asarray(_tm, dtype=np.float64))
            scm_clean_score_chunks.append(np.asarray(scm.score(r_cpu, pb_cpu), dtype=np.float64))

            enc_h = getattr(out, "encoder_last_hidden_state", None)
            if emm_monitor.is_fitted and enc_h is not None:
                enc_h_cpu = [t.detach().cpu() for t in enc_h] if isinstance(enc_h, (list, tuple)) else enc_h.detach().cpu()
                emm_clean_score_chunks.append(np.asarray(emm_monitor.score_batches([enc_h_cpu]), dtype=np.float64))
                del enc_h_cpu
            del lgt_cpu, r_cpu, pb_cpu, out

    esm_clean_scores = np.concatenate(esm_clean_score_chunks, axis=0)
    esm_clean_flags = esm_clean_scores >= esm_fitted.fused_thresh
    esm_clean_fpr = float(np.mean(esm_clean_flags)) * 100.0
    esm_clean_k = int(np.sum(esm_clean_flags))

    all_clean_dropoffs = np.concatenate(cal_dropoffs_chunks + test_clean_dropoffs_chunks, axis=0)
    all_clean_margins = np.concatenate(cal_margins_chunks + test_clean_margins_chunks, axis=0)

    scm_clean_scores = np.concatenate(scm_clean_score_chunks, axis=0)
    scm_clean_flags = scm_clean_scores >= scm.fused_thresh
    scm_clean_fpr = float(np.mean(scm_clean_flags)) * 100.0
    test_clean_dec_cat = torch.cat(test_clean_dec_logits, dim=0)
    box_clean_counts = box_monitor.count_active_boxes(test_clean_dec_cat)
    box_clean_flags = box_monitor.twosided_monitor.predict(box_clean_counts) > 0
    emm_clean_scores = (
        np.concatenate(emm_clean_score_chunks, axis=0)
        if (emm_monitor.is_fitted and emm_clean_score_chunks)
        else np.zeros(n_test, dtype=np.float64)
    )
    emm_clean_flags = (emm_clean_scores >= emm_monitor.fused_thresh) if emm_monitor.is_fitted else np.zeros(n_test, dtype=bool)
    emm_clean_fpr = float(np.mean(emm_clean_flags)) * 100.0
    union_3ch_fpr = float(np.mean(esm_clean_flags | scm_clean_flags | box_clean_flags)) * 100.0
    union_4ch_fpr = float(np.mean(esm_clean_flags | scm_clean_flags | box_clean_flags | emm_clean_flags)) * 100.0

    defense_results: Dict[str, Any] = {
        "calibration_mode": calibration_mode,
        "disjoint_calibration_image_count": len(disjoint_cal_ids),
        "target_fpr_pct": target_fpr * 100.0,
        "empirical_clean_fpr_pct": round(esm_clean_fpr, 2),
        "empirical_clean_fpr_wilson_95ci_pct": _compute_wilson_95ci_pct(esm_clean_k, n_test),
        "clean_mean_anomaly_score": round(float(np.mean(esm_clean_scores)), 4),
        "n_cal": n_cal,
        "n_test": n_test,
        "fused_threshold": round(esm_fitted.fused_thresh, 4),
        "union_bound_pct": round(union_4ch_fpr, 2),
        "union_bound_3ch_pct": round(union_3ch_fpr, 2),
        "union_bound_4ch_pct": round(union_4ch_fpr, 2),
        "attacks": {},
    }

    scm_results = {
        "target_fpr_pct": target_fpr * 100.0,
        "empirical_clean_fpr_pct": round(scm_clean_fpr, 2),
        "fused_threshold": round(scm.fused_thresh, 4),
        "attacks": {},
    }

    emm_results: Dict[str, Any] = {
        "target_fpr_pct": target_fpr * 100.0,
        "empirical_clean_fpr_pct": round(emm_clean_fpr, 2),
        "empirical_clean_fpr_wilson_95ci_pct": _compute_wilson_95ci_pct(int(np.sum(emm_clean_flags)), n_test),
        "fused_threshold": round(emm_monitor.fused_thresh, 4) if emm_monitor.is_fitted else None,
        "attacks": {},
    }

    import sklearn.metrics as skm
    test_adv_dec_logits_dict: Dict[str, torch.Tensor] = {}
    adv_aqsm_dropoffs: Optional[np.ndarray] = None
    adv_aqsm_margins: Optional[np.ndarray] = None
    for atk_name, adv_full in adv_dict.items():
        esm_adv_chunks: List[np.ndarray] = []
        scm_adv_chunks: List[np.ndarray] = []
        emm_adv_chunks: List[np.ndarray] = []
        aqsm_d_chunks: List[np.ndarray] = []
        aqsm_m_chunks: List[np.ndarray] = []
        test_adv_dec_lgt: List[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, n_test, bsz):
                start_idx = eval_offset + i
                end_idx = min(start_idx + bsz, eval_offset + n_test)
                b = adv_full[start_idx : end_idx]
                if hasattr(b, "to"):
                    b = b.to(device)
                out = wrapper.model(b)
                lgt_cpu = (
                    out.enc_outputs_class if hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None else out.logits
                ).detach().cpu()
                r_cpu = (
                    out.init_reference_points if hasattr(out, "init_reference_points") and out.init_reference_points is not None else out.pred_boxes
                ).detach().cpu()
                pb_cpu = out.pred_boxes.detach().cpu()
                test_adv_dec_lgt.append(out.logits.detach().cpu())

                esm_adv_chunks.append(np.asarray(esm_fitted.score(lgt_cpu), dtype=np.float64))
                if atk_name == "aqsm":
                    _ad, _am = EncoderSelectionMonitor.extract_features_from_logits(lgt_cpu, num_queries=n_q_model)
                    aqsm_d_chunks.append(np.asarray(_ad, dtype=np.float64))
                    aqsm_m_chunks.append(np.asarray(_am, dtype=np.float64))
                scm_adv_chunks.append(np.asarray(scm.score(r_cpu, pb_cpu), dtype=np.float64))

                enc_h = getattr(out, "encoder_last_hidden_state", None)
                if emm_monitor.is_fitted and enc_h is not None:
                    enc_h_cpu = [t.detach().cpu() for t in enc_h] if isinstance(enc_h, (list, tuple)) else enc_h.detach().cpu()
                    emm_adv_chunks.append(np.asarray(emm_monitor.score_batches([enc_h_cpu]), dtype=np.float64))
                    del enc_h_cpu
                del lgt_cpu, r_cpu, pb_cpu, out

        # Đánh giá ESM trên cùng batch đã suy luận (Streaming)
        if atk_name == "aqsm" and aqsm_d_chunks:
            adv_aqsm_dropoffs = np.concatenate(aqsm_d_chunks, axis=0)
            adv_aqsm_margins = np.concatenate(aqsm_m_chunks, axis=0)
        scores_adv_esm = np.concatenate(esm_adv_chunks, axis=0)
        adv_hits = scores_adv_esm >= esm_fitted.fused_thresh
        tpr_esm = float(np.mean(adv_hits)) * 100.0
        adv_k = int(np.sum(adv_hits))
        all_lbls = np.concatenate([np.zeros(n_test), np.ones(n_test)])
        try:
            auroc_esm = float(skm.roc_auc_score(all_lbls, np.concatenate([esm_clean_scores, scores_adv_esm])))
        except Exception:
            auroc_esm = 0.5000
        defense_results["attacks"][atk_name] = {
            "tpr_detection_rate_pct": round(tpr_esm, 2),
            "tpr_wilson_95ci_pct": _compute_wilson_95ci_pct(adv_k, n_test),
            "auroc": round(auroc_esm, 4),
            "mean_anomaly_score": round(float(np.mean(scores_adv_esm)), 4),
        }
        print(f"   + [ESM] {atk_name.upper():12s}: TPR = {tpr_esm:5.2f}% | AUROC = {auroc_esm:.4f}")

        test_adv_dec_logits_dict[atk_name] = torch.cat(test_adv_dec_lgt, dim=0)
        del test_adv_dec_lgt
        scores_adv_scm = np.concatenate(scm_adv_chunks, axis=0)
        tpr_scm = float(np.mean(scores_adv_scm >= scm.fused_thresh)) * 100.0
        all_scs = np.concatenate([scm_clean_scores, scores_adv_scm])
        try:
            auroc_scm = float(skm.roc_auc_score(all_lbls, all_scs))
        except Exception:
            auroc_scm = 0.5000

        scm_results["attacks"][atk_name] = {
            "tpr_detection_rate_pct": round(tpr_scm, 2),
            "auroc": round(auroc_scm, 4),
            "mean_anomaly_score": round(float(np.mean(scores_adv_scm)), 4),
        }
        print(f"   + [SCM] {atk_name.upper():12s}: TPR = {tpr_scm:5.2f}% | AUROC = {auroc_scm:.4f}")

        if emm_monitor.is_fitted and emm_adv_chunks:
            scores_adv_emm = np.concatenate(emm_adv_chunks, axis=0)
            emm_hits = scores_adv_emm >= emm_monitor.fused_thresh
            tpr_emm = float(np.mean(emm_hits)) * 100.0
            try:
                auroc_emm = float(skm.roc_auc_score(all_lbls, np.concatenate([emm_clean_scores, scores_adv_emm])))
            except Exception:
                auroc_emm = 0.5000
            emm_results["attacks"][atk_name] = {
                "tpr_detection_rate_pct": round(tpr_emm, 2),
                "tpr_wilson_95ci_pct": _compute_wilson_95ci_pct(int(np.sum(emm_hits)), n_test),
                "auroc": round(auroc_emm, 4),
                "mean_anomaly_score": round(float(np.mean(scores_adv_emm)), 4),
            }
            print(f"   + [EMM] {atk_name.upper():12s}: TPR = {tpr_emm:5.2f}% | AUROC = {auroc_emm:.4f}")
        gc.collect()

    defense_results["spatial_consistency_monitor"] = scm_results
    defense_results["encoder_memory_monitor"] = emm_results
    defense_results["calibration_stability"] = compute_repeated_calibration_stability(
        clean_dropoffs=all_clean_dropoffs,
        clean_margins=all_clean_margins,
        adv_aqsm_dropoffs=adv_aqsm_dropoffs,
        adv_aqsm_margins=adv_aqsm_margins,
        n_cal=n_cal,
        target_fpr=target_fpr,
        n_splits=20,
        seed=RANDOM_SEED,
    )
    box_count_eval = box_monitor.evaluate_cohort(
        test_clean_dec_cat,
        test_adv_dec_logits_dict,
    )
    del test_clean_dec_logits, test_clean_dec_cat, test_adv_dec_logits_dict
    gc.collect()
    defense_results["box_count_monitor"] = box_count_eval
    print(
        f"   + [BoxWatchdog] Clean FPR(upper/2-sided)={box_count_eval['clean_fpr_upper_pct']:.2f}% / {box_count_eval['clean_fpr_twosided_pct']:.2f}% | "
        f"Clean boxes={box_count_eval['clean_box_stats']['mean']:.2f}"
    )
    for atk_k, b_info in box_count_eval["attacks"].items():
        print(
            f"     - {atk_k.upper():10s}: boxes={b_info['box_stats']['mean']:5.2f} +- {b_info['box_stats']['std']:4.2f} "
            f"(p95={b_info['box_stats']['p95']:.1f}, max={b_info['box_stats']['max']:.0f}) | "
            f"TPR(upper)={b_info['tpr_upper_pct']:5.2f}% | TPR(2-sided)={b_info['tpr_twosided_pct']:5.2f}% | AUROC(2-sided)={b_info['auroc_twosided']:.4f}"
        )

    # Đánh giá tấn công thích ứng White-Box Adaptive Evasion
    avail_test = n_test
    n_adapt = min(n_adaptive, avail_test)
    adapt_start = eval_offset
    test_adaptive_imgs = clean_imgs[adapt_start : adapt_start + n_adapt]
    adapt_gt = dataset.gt_list[adapt_start : adapt_start + n_adapt] if hasattr(dataset, "gt_list") else None
    adaptive_results = run_adaptive_evasion_test(
        wrapper=wrapper,
        clean_imgs=test_adaptive_imgs,
        esm_monitor=esm_fitted,
        n_samples=len(test_adaptive_imgs),
        lambdas=[0.2, 0.5, 1.0, 2.0],
        batch_size=bsz,
        gt_list=adapt_gt,
    )
    defense_results["adaptive_evasion"] = adaptive_results

    # Bổ sung thực nghiệm White-Box Adaptive Evasion thật cho SCM, ActiveBoxCountMonitor (BCM), EMM & 4-Channel Joint Ensemble
    adapt_hf = dataset.hf_labels[adapt_start : adapt_start + n_adapt] if getattr(dataset, "hf_labels", None) is not None else None
    defense_results["adaptive_scm_evasion"] = run_adaptive_monitor_suite_test(
        wrapper=wrapper,
        clean_imgs=test_adaptive_imgs,
        target_mode="scm",
        scm_monitor=scm,
        n_samples=len(test_adaptive_imgs),
        lambdas=[0.5, 1.0, 2.0],
        batch_size=bsz,
        gt_list=adapt_gt,
        hf_labels=adapt_hf,
    )
    defense_results["adaptive_bcm_evasion"] = run_adaptive_monitor_suite_test(
        wrapper=wrapper,
        clean_imgs=test_adaptive_imgs,
        target_mode="bcm",
        box_monitor=box_monitor,
        n_samples=len(test_adaptive_imgs),
        lambdas=[0.5, 1.0, 2.0],
        batch_size=bsz,
        gt_list=adapt_gt,
        hf_labels=adapt_hf,
    )
    if emm_monitor.is_fitted:
        defense_results["adaptive_emm_evasion"] = run_adaptive_monitor_suite_test(
            wrapper=wrapper,
            clean_imgs=test_adaptive_imgs,
            target_mode="emm",
            emm_monitor=emm_monitor,
            n_samples=len(test_adaptive_imgs),
            lambdas=[0.5, 1.0, 2.0],
            batch_size=bsz,
            gt_list=adapt_gt,
            hf_labels=adapt_hf,
        )
    defense_results["adaptive_ensemble_evasion"] = run_adaptive_monitor_suite_test(
        wrapper=wrapper,
        clean_imgs=test_adaptive_imgs,
        target_mode="ensemble",
        esm_monitor=esm_fitted,
        scm_monitor=scm,
        box_monitor=box_monitor,
        emm_monitor=emm_monitor if emm_monitor.is_fitted else None,
        n_samples=len(test_adaptive_imgs),
        lambdas=[1.0, 2.0],
        batch_size=bsz,
        gt_list=adapt_gt,
        hf_labels=adapt_hf,
    )

    # Đánh giá kiến trúc gia cố SQA: tự động chạy live nếu bật --run_sqa_ablation HOẶC nếu file cũ khác model/n_images
    print("\n[Defense Eval] Đánh giá Đề xuất Gia cố Kiến trúc SQA (Zero-Shot Static Query Augmentation)...")
    sdir_sqa = get_summary_json_dir()
    existing_sqa_file = sdir_sqa / "hardening_evaluation_results.json"
    has_matching_sqa_provenance = False
    if existing_sqa_file.exists():
        try:
            import json as _json
            with open(existing_sqa_file, "r", encoding="utf-8") as _fp:
                _prev_sqa = _json.load(_fp)
            has_matching_sqa_provenance = (
                str(_prev_sqa.get("model")) == str(wrapper.pretrained_model_name)
                and int(_prev_sqa.get("n_images", -1)) == int(n_actual)
            )
        except Exception:
            has_matching_sqa_provenance = False

    has_any_sqa_provenance = existing_sqa_file.exists() or (sdir_sqa / "sqa_controls_and_adaptive_summary.json").exists()
    need_live_sqa = run_sqa_ablation or (not has_matching_sqa_provenance)
    empirical_ablation = None
    if need_live_sqa and hasattr(dataset, "gt_list") and len(dataset.gt_list) > 0 and "aqsm" in adv_dict:
        try:
            print("   [Task 8] Đang thực hiện Live Forward Pass cho SQA Ablation...")
            empirical_ablation = evaluate_sqa_empirical_ablation(
                model_wrapper=wrapper,
                clean_imgs=clean_imgs,
                adv_imgs=adv_dict["aqsm"],
                gt_list=dataset.gt_list,
                batch_size=bsz,
                adv_taskpgd_imgs=adv_dict.get("taskpgd"),
                adaptive_steps=get_pgd_num_steps(),
                n_adaptive_samples=min(n_adapt, 50),
            )
        except Exception as e:
            print(f"   [CẢNH BÁO] Không thể chạy live SQA ablation ({e}).")

    if empirical_ablation is not None or has_any_sqa_provenance:
        sqa_results = evaluate_sqa_hardening(
            empirical_ablation=empirical_ablation,
            summary_dir=sdir_sqa,
            model_name=wrapper.pretrained_model_name,
        )
        sqa_results["n_images"] = int(n_actual)
    else:
        print("   [CẢNH BÁO] Chưa có SQA provenance và live ablation không khả dụng; ghi kết quả trạng thái pending.")
        sqa_results = {
            "experiment": "Section 7.2: Empirical Validation of Architectural Hardening via Static Query Augmentation",
            "model": wrapper.pretrained_model_name,
            "status": "pending_sqa_controls_run",
            "results": {},
        }
    defense_results["sqa_hardening"] = sqa_results

    summary_json_dir = get_summary_json_dir()
    summary_json_dir.mkdir(parents=True, exist_ok=True)

    # Lưu kết quả JSON Table 11
    summary_path = summary_json_dir / "defense_esm_evaluation.json"
    save_json(defense_results, summary_path)
    print(f"\n>>> Đã lưu kết quả thực nghiệm phòng thủ Table 11 ra: {summary_path}")

    # Lưu alias tương thích ngược defense_evaluation_summary.json
    summary_path_alias = summary_json_dir / "defense_evaluation_summary.json"
    save_json(defense_results, summary_path_alias)
    print(f">>> Đã lưu alias Table 11 ra: {summary_path_alias}")

    hardening_path = summary_json_dir / "hardening_evaluation_results.json"
    save_hardening_results(sqa_results, hardening_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return defense_results


def main():
    parser = create_base_parser("Empirical Defense & Adaptive Evasion Evaluation (Table 11)", task_name="Task 8")
    parser.add_argument("--cal_ratio", type=float, default=0.3, help="Tỷ lệ chia nội bộ fallback nếu thư mục ảnh không có tập hiệu chuẩn độc lập (mặc định 30%%)")
    parser.add_argument("--n_cal_disjoint", type=int, default=get_disjoint_cal_size(), help="Số ảnh sạch hiệu chuẩn KHÔNG GIAO lấy từ phần còn lại của val2017 (mặc định 500)")
    parser.add_argument("--n_adaptive", type=int, default=500, help="Số lượng ảnh kiểm thử tấn công thích ứng (mặc định 500)")
    parser.add_argument("--run_sqa_ablation", action="store_true", help="Chạy trực tiếp Forward Pass thực tế qua Deformable Decoder trên GPU để đánh giá SQA và các controls")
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

    audit_logger = ExperimentAuditLogger(task_name="task8_defense_evaluation")
    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()

    dataset = FlexibleCOCODataset(
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        img_size=get_img_size(),
        id2label=wrapper.model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=args.max_samples,
    )

    audit_logger.log_metadata({
        "folder_image": str(args.folder_image),
        "total_images": len(dataset),
        "batch_size": batch_size,
        "threads": args.threads,
        "device": str(device),
        "hardware_info": hw_info,
        "random_seed": RANDOM_SEED,
        "model_name": chosen_model,
        "defense_name": "EncoderSelectionMonitor (ESM)",
        "max_samples": args.max_samples,
    })

    defense_results = run_defense_evaluation(
        wrapper=wrapper,
        dataset=dataset,
        cal_ratio=args.cal_ratio,
        target_fpr=0.05,
        n_adaptive=args.n_adaptive,
        cache_dir=args.cache_dir,
        audit_logger=audit_logger,
        run_sqa_ablation=args.run_sqa_ablation,
        batch_size=batch_size,
        n_cal_disjoint=args.n_cal_disjoint,
    )

    audit_logger.log_step(
        step_name="Defense_Evaluation_Complete",
        step_idx=1,
        total_steps=1,
        metrics={
            "clean_fpr": defense_results["empirical_clean_fpr_pct"],
            "aqsm_tpr": defense_results["attacks"]["aqsm"]["tpr_detection_rate_pct"],
            "vanishing_tpr": defense_results["attacks"]["vanishing"]["tpr_detection_rate_pct"],
            "task_pgd_tpr": defense_results["attacks"]["taskpgd"]["tpr_detection_rate_pct"],
        },
    )
    audit_logger.close()
    del dataset, wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print("\n[HOÀN THÀNH TOÀN BỘ] Task 8: Defense Evaluation thành công!")


if __name__ == "__main__":
    main()
