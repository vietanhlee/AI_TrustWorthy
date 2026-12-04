# -*- coding: utf-8 -*-
"""
Module: paper_1_aqsm_mechanism.experiments.tasks.task5_matched_sweep
Mục đích: Thực hiện quét đa họ cơ chế tấn công & ngân sách nhiễu không bão hòa (Multi-Family Matched-Budget Sweep)
với lịch bước PGD cố định T = 15 qua các mức eps in {1, 2, 4, 8, 16}/255:
  1. Bao phủ 8 họ cơ chế tấn công độc lập + đối chứng nhiễu Gauss:
     (`aqsm`, `mem_reg_aqsm`, `pure_memory`, `enc_attn`, `vanishing`, `fabrication`, `box_misalign`, `taskpgd`, `gaussian_noise`).
  2. Đo đồng thời mAP@50, mAP@50:95, Unweighted Turnover, Confidence-Weighted Turnover,
     DCG Rank-Weighted Turnover, Top-25 Eviction, GT Coverage, Encoder Cosine và Decoder Confidence/Box Drift.
  3. Ước lượng tương quan chéo theo từng mức epsilon cố định, trên vùng chưa bão hòa (10% <= mAP@50 <= Clean - 2%),
     tách riêng nội bộ từng cụm (within-cluster), và kiểm định hồi quy chẩn đoán 2 tầng `Encoder + Decoder`
     (cả cấp điều kiện LOO-CV R^2 lẫn cấp từng ảnh 5-Fold CV R^2).
  4. Tự động đối chiếu bộ chấm mAP nội bộ với `pycocotools.cocoeval.COCOeval` chính thức.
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
from scipy import stats
from tqdm import tqdm

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.adv_cache import load_cached_adv_images
from paper_1_aqsm_mechanism.core.attack_generator import DETRAttackGenerator
from paper_1_aqsm_mechanism.core.coco_gt import (
    compute_per_image_coco_aps,
    evaluate_coco_predictions,
    evaluate_coco_with_pycocotools,
    postprocess_rtdetr_predictions,
)
from paper_1_aqsm_mechanism.core.dataset_loader import FlexibleCOCODataset
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.core.mechanism_analyzer import (
    _box_iou_np,
    _cxcywh_to_xyxy_np,
    compute_weighted_selection_turnover,
    extract_encoder_components,
)
from paper_1_aqsm_mechanism.experiments.audit_logger import ExperimentAuditLogger
from paper_1_aqsm_mechanism.experiments.config import (
    RANDOM_SEED,
    SWEEP_EPSILONS,
    configure_cpu_threads,
    detect_hardware_environment,
    get_adv_cache_dir,
    get_device,
    get_img_size,
    get_legacy_low_eps_steps,
    get_pgd_num_steps,
    get_pgd_restarts,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
    resolve_pgd_schedule,
    update_experiment_paths,
)
from paper_1_aqsm_mechanism.utils.cli import create_base_parser
from paper_1_aqsm_mechanism.utils.io_helpers import save_json, write_csv_rows

CANONICAL_MULTI_FAMILY_ATTACKS: List[str] = [
    "aqsm",
    "mem_reg_aqsm",
    "pure_memory",
    "enc_attn",
    "vanishing",
    "fabrication",
    "box_misalign",
    "taskpgd",
    "gaussian_noise",
]


def _compute_rank_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Tính tương quan thứ hạng Spearman & Kendall kèm khoảng tin cậy Bootstrap 95% CI."""
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr, y_arr = x_arr[valid], y_arr[valid]
    n_pts = int(len(x_arr))
    if n_pts < 3 or np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        return {
            "n": n_pts,
            "spearman_rho": None,
            "spearman_p": None,
            "spearman_ci95": None,
            "kendall_tau": None,
            "kendall_p": None,
        }
    sp = stats.spearmanr(x_arr, y_arr)
    kd = stats.kendalltau(x_arr, y_arr)
    pr = stats.pearsonr(x_arr, y_arr)
    rho_ci = None
    if n_pts >= 5 and n_boot > 0:
        rng = np.random.RandomState(int(seed))
        boot_rhos: List[float] = []
        for _ in range(int(n_boot)):
            idx = rng.randint(0, n_pts, size=n_pts)
            xb, yb = x_arr[idx], y_arr[idx]
            if np.all(xb == xb[0]) or np.all(yb == yb[0]):
                continue
            rb = stats.spearmanr(xb, yb).statistic
            if not np.isnan(rb):
                boot_rhos.append(float(rb))
        if len(boot_rhos) >= 20:
            rho_ci = [
                round(float(np.percentile(boot_rhos, 2.5)), 4),
                round(float(np.percentile(boot_rhos, 97.5)), 4),
            ]
    return {
        "n": n_pts,
        "spearman_rho": round(float(sp.statistic), 4) if not np.isnan(sp.statistic) else None,
        "spearman_p": float(sp.pvalue) if not np.isnan(sp.pvalue) else None,
        "spearman_ci95": rho_ci,
        "pearson_r": round(float(pr.statistic), 4) if not np.isnan(pr.statistic) else None,
        "pearson_p": float(pr.pvalue) if not np.isnan(pr.pvalue) else None,
        "kendall_tau": round(float(kd.statistic), 4) if not np.isnan(kd.statistic) else None,
        "kendall_p": float(kd.pvalue) if not np.isnan(kd.pvalue) else None,
    }


def fit_ols_with_cv(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    feature_names: Sequence[str],
    cv_mode: str = "loo",
    n_folds: int = 5,
    seed: int = RANDOM_SEED,
    groups: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Ước lượng hồi quy tuyến tính bình phương tối thiểu (OLS + Ridge ổn định số 1e-6)
    kèm kiểm định chéo Leave-One-Out (`loo`) hoặc K-Fold (`kfold`) để so sánh công bằng
    khả năng dự báo sụt giảm độ chính xác giữa mô hình đơn tầng (Encoder hoặc Decoder)
    và mô hình chẩn đoán kết hợp hai tầng (`Encoder + Decoder`).

    `groups` (tùy chọn): mã nhóm cho từng quan sát (ví dụ chỉ số ảnh). Khi được cung cấp,
    K-Fold chia theo NHÓM (GroupKFold) để mọi cặp ảnh–attack của cùng một ảnh nằm trọn
    trong một fold, tránh rò rỉ thông tin giữa train/test do cùng ảnh xuất hiện nhiều lần.
    """
    X = np.asarray(X_raw, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y_raw, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[valid], y[valid]
    grp: Optional[np.ndarray] = None
    if groups is not None:
        grp = np.asarray(groups)[valid]
    n_obs, p_dim = X.shape
    if n_obs < max(p_dim + 3, 5) or np.std(y) < 1e-9:
        return {
            "n": int(n_obs),
            "features": list(feature_names),
            "status": "insufficient_observations_or_zero_variance",
            "r2_in_sample": None,
            "r2_cv": None,
            "aic": None,
            "spearman_pred_vs_true": None,
        }

    # Chuẩn hóa Z-score đặc trưng để hệ số hồi quy có thể so sánh trực tiếp biên độ
    x_mean = np.mean(X, axis=0, keepdims=True)
    x_std = np.maximum(np.std(X, axis=0, keepdims=True), 1e-8)
    Xz = (X - x_mean) / x_std
    X_des = np.column_stack([np.ones(n_obs, dtype=np.float64), Xz])

    def _solve_beta(Xd: np.ndarray, yt: np.ndarray) -> np.ndarray:
        reg = np.eye(Xd.shape[1], dtype=np.float64) * 1e-6
        reg[0, 0] = 0.0
        return np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ yt)

    beta_full = _solve_beta(X_des, y)
    y_hat_in = X_des @ beta_full
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res_in = float(np.sum((y - y_hat_in) ** 2))
    r2_in = 1.0 - ss_res_in / max(ss_tot, 1e-12)
    adj_r2 = 1.0 - (1.0 - r2_in) * (n_obs - 1.0) / max(float(n_obs - p_dim - 1), 1.0)
    k_params = p_dim + 2
    aic = float(n_obs * np.log(max(ss_res_in / n_obs, 1e-12)) + 2.0 * k_params)

    y_hat_cv = np.zeros_like(y)
    if cv_mode == "loo" and n_obs <= 200:
        for i in range(n_obs):
            mask = np.ones(n_obs, dtype=bool)
            mask[i] = False
            b_i = _solve_beta(X_des[mask], y[mask])
            y_hat_cv[i] = float(X_des[i] @ b_i)
    else:
        eff_folds = min(max(2, int(n_folds)), n_obs)
        rng = np.random.RandomState(int(seed))
        if grp is not None:
            # GroupKFold: hoán vị các nhóm (ảnh) rồi chia nhóm vào fold
            uniq = np.unique(grp)
            eff_folds = min(eff_folds, len(uniq))
            grp_folds = np.array_split(rng.permutation(uniq), eff_folds)
            folds = [np.flatnonzero(np.isin(grp, gf)) for gf in grp_folds]
        else:
            perm = rng.permutation(n_obs)
            folds = np.array_split(perm, eff_folds)
        for test_idx in folds:
            train_mask = np.ones(n_obs, dtype=bool)
            train_mask[test_idx] = False
            b_f = _solve_beta(X_des[train_mask], y[train_mask])
            y_hat_cv[test_idx] = X_des[test_idx] @ b_f

    ss_res_cv = float(np.sum((y - y_hat_cv) ** 2))
    r2_cv = 1.0 - ss_res_cv / max(ss_tot, 1e-12)
    sp_cv = _compute_rank_correlation(y_hat_cv, y, n_boot=0)

    return {
        "n": int(n_obs),
        "features": list(feature_names),
        "r2_in_sample": round(float(r2_in), 4),
        "adj_r2": round(float(adj_r2), 4),
        "r2_cv": round(float(r2_cv), 4),
        "cv_mode": "loo" if (cv_mode == "loo" and n_obs <= 200) else (
            f"{eff_folds}fold_grouped_by_image" if grp is not None else f"{eff_folds}fold"
        ),
        "aic": round(aic, 2),
        "spearman_cv_pred_vs_true": sp_cv["spearman_rho"],
        "standardized_betas": {
            fname: round(float(beta_full[idx + 1]), 4)
            for idx, fname in enumerate(feature_names)
        },
    }


def _flatten_post_encoder_hidden(hidden_states: Any) -> Optional[torch.Tensor]:
    """Chuẩn hóa `encoder_last_hidden_state` đa tầng thành tensor [B, S, C]."""
    if hidden_states is None:
        return None
    if isinstance(hidden_states, (list, tuple)):
        return torch.cat([t.flatten(2).transpose(1, 2) if t.ndim == 4 else t for t in hidden_states], dim=1)
    if hidden_states.ndim == 4:
        return hidden_states.flatten(2).transpose(1, 2)
    return hidden_states


def _dispatch_attack_batch(
    attacker: DETRAttackGenerator,
    atk_name: str,
    c_sub: torch.Tensor,
    restarts: int = 1,
    b_ids: Optional[Sequence[int]] = None,
    b_hf: Optional[Sequence[Dict[str, Any]]] = None,
    seed: int = RANDOM_SEED,
) -> torch.Tensor:
    """Điều phối sinh lô ảnh đối kháng theo đúng tên cơ chế chuẩn hóa."""
    key = atk_name.strip().lower()
    if key == "aqsm":
        return attacker.generate_query_selection_attack(
            c_sub,
            lambda_rank=1.2,
            lambda_elev=0.5,
            bg_seed=42,
            restarts=restarts,
            image_ids=b_ids,
        )
    if key in ("mem_reg_aqsm", "aqsm_mem_constrained", "memory_isolated_query"):
        return attacker.generate_memory_isolated_query_attack(
            c_sub,
            lambda_rank=1.2,
            lambda_elev=0.5,
            lambda_mem=20.0,
            bg_seed=42,
            image_ids=b_ids,
        )
    if key in ("pure_memory", "mem_disrupt"):
        return attacker.generate_pure_memory_attack(c_sub)
    if key in ("enc_attn", "encoder_attention"):
        return attacker.generate_encoder_attention_attack(c_sub)
    if key in ("vanishing", "query_vanishing"):
        return attacker.generate_vanishing_attack(
            c_sub,
            restarts=restarts,
            image_ids=b_ids,
        )
    if key in ("fabrication", "query_fabrication"):
        return attacker.generate_fabrication_attack(c_sub)
    if key in ("box_misalign", "box_misalignment"):
        return attacker.generate_box_misalignment_attack(
            c_sub,
            restarts=restarts,
            image_ids=b_ids,
        )
    if key in ("gaussian_noise", "noise"):
        return attacker.generate_random_noise(
            c_sub,
            noise_type="gaussian",
            sigma=attacker.epsilon,
            seed=seed,
        )
    if key in ("taskpgd", "task_pgd"):
        return attacker.generate_standard_task_pgd(
            c_sub,
            hf_labels=list(b_hf) if b_hf is not None else None,
            restarts=restarts,
            image_ids=b_ids,
        )
    raise ValueError(f"Họ tấn công không được hỗ trợ trong Task 5: '{atk_name}'")


def run_matched_budget_sweep(
    wrapper: RTDETRModelWrapper,
    clean_imgs: Any,
    gt_list: List[Dict[str, Any]],
    image_ids: Sequence[int],
    epsilons: Optional[List[float]] = None,
    batch_size: int = 10,
    cache_dir: Optional[Path] = None,
    audit_logger: Any = None,
    hf_labels: Optional[Sequence[Dict[str, Any]]] = None,
    attacks: Optional[Sequence[str]] = None,
    pgd_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Quét đa họ tấn công qua chuỗi ngân sách L_inf (cố định số bước PGD T=15),
    đo đầy đủ chẩn đoán Encoder/Decoder và đối chiếu pycocotools.
    """
    model = wrapper.model
    model.eval()
    device = wrapper.device
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"
    n_eval = len(gt_list)
    eps_list = list(epsilons) if epsilons else list(SWEEP_EPSILONS)
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    resolved_hf_labels = hf_labels if hf_labels is not None else getattr(clean_imgs, "hf_labels", None)
    eff_pgd_steps = int(pgd_steps) if pgd_steps is not None else get_pgd_num_steps()
    eff_restarts = get_pgd_restarts()
    use_legacy_trunc = get_legacy_low_eps_steps()

    attacks_list = list(attacks) if attacks else list(CANONICAL_MULTI_FAMILY_ATTACKS)

    def _fmt_eps_label(eps_val: float) -> str:
        val_255 = float(eps_val * 255.0)
        return str(int(round(val_255))) if abs(val_255 - round(val_255)) < 1e-5 else f"{val_255:g}"

    print("\n==================================================================")
    print(f" [Matched-Budget Sweep] Quét L_inf qua eps={[f'{_fmt_eps_label(e)}/255' for e in eps_list]}")
    print(f" Quy mô: N={n_eval} ảnh | Số họ tấn công: {len(attacks_list)} ({attacks_list})")
    print("==================================================================")

    sweep_results: Dict[str, Dict[str, Any]] = {
        atk: {f"eps_{_fmt_eps_label(e)}": {} for e in eps_list}
        for atk in attacks_list
    }
    raw_rows: List[List[Any]] = []
    all_points_for_corr: List[Dict[str, Any]] = []
    per_image_regression_records: List[Dict[str, float]] = []

    print(">>> Đánh giá Clean Baseline & lưu đặc trưng tham chiếu tầng Encoder/Decoder...")
    clean_preds: List[Dict[str, np.ndarray]] = []
    clean_topk_ind_all: List[np.ndarray] = []
    clean_enc_scores_all: List[np.ndarray] = []
    clean_top15_idx_all: List[np.ndarray] = []
    clean_dec_top10_conf_all: List[float] = []
    clean_dec_top10_boxes_all: List[np.ndarray] = []

    with torch.no_grad():
        for start in tqdm(range(0, n_eval, batch_size), desc="Clean Eval"):
            end = min(n_eval, start + batch_size)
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
            clean_dec_top10_conf_all.extend(c_top_dec_p.mean(dim=-1).cpu().numpy().tolist())
            clean_dec_top10_boxes_all.extend([c_top_dec_boxes[b] for b in range(end - start)])

            c_comp = extract_encoder_components(model, c_sub)
            c_ind = c_comp["topk_ind"].cpu().numpy()
            c_enc_sc = torch.sigmoid(c_comp["enc_outputs_class"]).max(dim=-1).values
            top15_k = min(15, c_enc_sc.shape[1])
            c_top15 = torch.topk(c_enc_sc, k=top15_k, dim=-1).indices.cpu().numpy()
            c_enc_sc_np = c_enc_sc.cpu().numpy()
            for b in range(end - start):
                clean_topk_ind_all.append(c_ind[b])
                clean_enc_scores_all.append(c_enc_sc_np[b])
                clean_top15_idx_all.append(c_top15[b])

    clean_metrics = evaluate_coco_predictions(clean_preds, gt_list)
    clean_ap50_per_img, _ = compute_per_image_coco_aps(clean_preds, gt_list)
    clean_map50 = float(clean_metrics["mAP@50"])
    clean_map95 = float(clean_metrics["mAP@50:95"])
    print(f"    Clean Baseline: mAP@50 = {clean_map50:.2f}% | mAP@50:95 = {clean_map95:.2f}%\n")

    max_eps_int = max(int(round(e * 255.0)) for e in eps_list) if eps_list else 16
    parity_preds_store: Dict[str, List[Dict[str, np.ndarray]]] = {"clean": clean_preds}

    for eps in eps_list:
        eps_val_255 = float(eps * 255.0)
        is_int_eps = abs(eps_val_255 - round(eps_val_255)) < 1e-5
        eps_int = int(round(eps_val_255))
        eps_label = str(eps_int) if is_int_eps else f"{eps_val_255:g}"
        eps_num = f"{eps_label}/255"
        eps_key = f"eps_{eps_label}"
        step_i, alpha_i = resolve_pgd_schedule(
            eps,
            base_steps=eff_pgd_steps,
            legacy_low_eps_steps=use_legacy_trunc,
        )
        print(f"\n---> Ngân sách: eps = {eps_num} ({eps:.5f}) | PGD Steps = {step_i} | Alpha = {alpha_i:.5f}")

        attacker = DETRAttackGenerator(
            model_wrapper=wrapper,
            epsilon=eps,
            alpha=alpha_i,
            num_steps=step_i,
        )

        for atk in attacks_list:
            atk_preds: List[Dict[str, np.ndarray]] = []
            evicted_list: List[float] = []
            conf_turn_list: List[float] = []
            dcg_turn_list: List[float] = []
            top25_evict_list: List[float] = []
            evict15_list: List[float] = []
            gt_cov_iou30_list: List[float] = []
            gt_cov_center_list: List[float] = []
            post_enc_cos_list: List[float] = []
            pre_dec_cos_list: List[float] = []
            dec_conf_drop_list: List[float] = []
            dec_box_drift_list: List[float] = []

            adv_all = None
            if is_int_eps and atk in ("aqsm", "vanishing", "taskpgd"):
                try:
                    adv_all, cache_meta = load_cached_adv_images(
                        attack=atk,
                        eps_num=eps_int,
                        n_eval=n_eval,
                        clean_imgs=clean_imgs,
                        expected_image_ids=image_ids,
                        cache_dir=cdir,
                        wrapper=wrapper,
                        allow_onthefly=False,
                        steps=step_i,
                        hf_labels=resolved_hf_labels,
                    )
                    print(f"      [Cache Hit] Đã nạp cache trên đĩa cho {atk.upper()} (eps={eps_num}, T={cache_meta.get('steps', step_i)}, sha256={str(cache_meta.get('cache_sha256', 'N/A'))[:12]})")
                except Exception:
                    adv_all = None

            with tqdm(total=n_eval, desc=f"  Eval {atk.upper()} ({eps_num})", unit="img") as pbar:
                for start in range(0, n_eval, batch_size):
                    end = min(n_eval, start + batch_size)
                    c_sub = clean_imgs[start:end]
                    if hasattr(c_sub, "to"):
                        c_sub = c_sub.to(device)
                    b_ids = list(image_ids[start:end]) if image_ids is not None else None
                    b_hf = resolved_hf_labels[start:end] if resolved_hf_labels is not None else None

                    if adv_all is not None:
                        a_sub = adv_all[start:end]
                    else:
                        a_sub = _dispatch_attack_batch(
                            attacker=attacker,
                            atk_name=atk,
                            c_sub=c_sub,
                            restarts=eff_restarts,
                            b_ids=b_ids,
                            b_hf=b_hf,
                            seed=RANDOM_SEED,
                        )

                    if hasattr(a_sub, "to"):
                        a_sub = a_sub.to(device)

                    with torch.no_grad():
                        out = model(a_sub)
                        atk_preds.extend(postprocess_rtdetr_predictions(out.logits, out.pred_boxes, mode=pp_mode, max_dets=100))

                        # Chẩn đoán đầu ra tầng Decoder (Confidence Drop & Set-Minimum Box Drift)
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
                        anchors_sig = torch.sigmoid(a_comp["anchors"]).squeeze(0).cpu().numpy()

                        c_post = _flatten_post_encoder_hidden(c_comp.get("encoder_last_hidden_state"))
                        a_post = _flatten_post_encoder_hidden(a_comp.get("encoder_last_hidden_state"))
                        if c_post is not None and a_post is not None:
                            post_cos_b = F.cosine_similarity(c_post, a_post, dim=-1).mean(dim=-1).cpu().numpy()
                        else:
                            post_cos_b = F.cosine_similarity(c_comp["source_flatten"], a_comp["source_flatten"], dim=-1).mean(dim=-1).cpu().numpy()
                        pre_cos_b = F.cosine_similarity(c_comp["source_flatten"], a_comp["source_flatten"], dim=-1).mean(dim=-1).cpu().numpy()

                        post_enc_cos_list.extend(post_cos_b.tolist())
                        pre_dec_cos_list.extend(pre_cos_b.tolist())

                        for b in range(end - start):
                            idx_global = start + b
                            ic_b = clean_topk_ind_all[idx_global]
                            sc_b = clean_enc_scores_all[idx_global]
                            ia_b = a_ind[b]

                            w_turn = compute_weighted_selection_turnover(sc_b, ic_b, ia_b)
                            evicted_list.append(w_turn["unweighted_turnover_pct"] / 100.0)
                            conf_turn_list.append(w_turn["conf_weighted_turnover_pct"])
                            dcg_turn_list.append(w_turn["dcg_rank_weighted_turnover_pct"])
                            top25_evict_list.append(w_turn["top25_evicted_from_nq_pct"])
                            evict15_list.append(float(np.mean(~np.isin(clean_top15_idx_all[idx_global], ia_b))) * 100.0)

                            c_conf_i = clean_dec_top10_conf_all[idx_global]
                            dec_conf_drop_list.append(float(c_conf_i - a_top10_p[b]))
                            c_boxes_i = clean_dec_top10_boxes_all[idx_global]
                            a_boxes_i = a_topm_boxes[b]
                            pw_l1 = np.sum(np.abs(c_boxes_i[:, None, :] - a_boxes_i[None, :, :]), axis=-1)
                            dec_box_drift_list.append(float(np.mean(np.min(pw_l1, axis=1))))

                            gt_i = gt_list[idx_global]
                            gt_boxes = gt_i.get("boxes_xyxy", np.zeros((0, 4), dtype=np.float32))
                            crowd_mask = gt_i.get("iscrowd", np.zeros((len(gt_boxes),), dtype=bool))
                            non_crowd = gt_boxes[~np.asarray(crowd_mask, dtype=bool)] if len(gt_boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
                            if len(non_crowd) > 0:
                                sel_anchors = anchors_sig[ia_b]
                                cx_a, cy_a = sel_anchors[:, 0], sel_anchors[:, 1]
                                in_x = (cx_a[:, None] >= non_crowd[None, :, 0]) & (cx_a[:, None] <= non_crowd[None, :, 2])
                                in_y = (cy_a[:, None] >= non_crowd[None, :, 1]) & (cy_a[:, None] <= non_crowd[None, :, 3])
                                gt_cov_center_list.append(float(np.mean(np.any(in_x & in_y, axis=0))) * 100.0)
                                sel_xyxy = _cxcywh_to_xyxy_np(sel_anchors)
                                ious_sel = _box_iou_np(sel_xyxy, non_crowd)
                                gt_cov_iou30_list.append(float(np.mean(ious_sel.max(axis=0) >= 0.30)) * 100.0)

                    pbar.update(end - start)

            if eps_int == max_eps_int and atk in ("aqsm", "taskpgd", "vanishing"):
                parity_preds_store[f"{atk}_eps{eps_int}"] = atk_preds

            m = evaluate_coco_predictions(atk_preds, gt_list)
            ap50_per_img, _ = compute_per_image_coco_aps(atk_preds, gt_list)
            valid_ap = ap50_per_img[~np.isnan(ap50_per_img)]
            mean_ap_i = float(np.mean(valid_ap)) if len(valid_ap) > 0 else 0.0

            # Lưu dữ liệu cấp từng ảnh cho hồi quy 2 tầng Encoder + Decoder (ở mức chưa bão hòa 4/255 hoặc mức cực đại)
            if eps_int in (4, max_eps_int) and atk != "gaussian_noise":
                for idx_i in range(n_eval):
                    if np.isfinite(clean_ap50_per_img[idx_i]) and np.isfinite(ap50_per_img[idx_i]):
                        per_image_regression_records.append({
                            # Khóa nhóm cho GroupKFold + truy vết nguồn gốc cặp ảnh–attack
                            "image_index": int(idx_i),  # chỉ số ảnh toàn cohort (n_eval)
                            "attack": str(atk),
                            "eps_int": int(eps_int),
                            "ap50_drop": float(clean_ap50_per_img[idx_i] - ap50_per_img[idx_i]),
                            "unweighted_turnover": float(evicted_list[idx_i] * 100.0),
                            "dcg_turnover": float(dcg_turn_list[idx_i]),
                            "conf_turnover": float(conf_turn_list[idx_i]),
                            "enc_mem_drift": float(1.0 - post_enc_cos_list[idx_i]),
                            "dec_conf_drop": float(dec_conf_drop_list[idx_i]),
                            "dec_box_drift": float(dec_box_drift_list[idx_i]),
                        })

            map50 = float(m["mAP@50"])
            map95 = float(m["mAP@50:95"])
            mean_evict = float(np.mean(evicted_list)) if evicted_list else float("nan")
            mean_conf_turn = float(np.mean(conf_turn_list)) if conf_turn_list else float("nan")
            mean_dcg_turn = float(np.mean(dcg_turn_list)) if dcg_turn_list else float("nan")
            mean_top25_evict = float(np.mean(top25_evict_list)) if top25_evict_list else float("nan")
            mean_evict15 = float(np.mean(evict15_list)) if evict15_list else float("nan")
            mean_cov_iou30 = float(np.mean(gt_cov_iou30_list)) if gt_cov_iou30_list else float("nan")
            mean_cov_center = float(np.mean(gt_cov_center_list)) if gt_cov_center_list else float("nan")
            mean_post_cos = float(np.mean(post_enc_cos_list)) if post_enc_cos_list else float("nan")
            mean_pre_cos = float(np.mean(pre_dec_cos_list)) if pre_dec_cos_list else float("nan")
            mean_dec_conf_drop = float(np.mean(dec_conf_drop_list)) if dec_conf_drop_list else float("nan")
            mean_dec_box_drift = float(np.mean(dec_box_drift_list)) if dec_box_drift_list else float("nan")
            rel_drop = float((clean_map50 - map50) / max(clean_map50, 1e-4) * 100.0)

            sweep_results[atk][eps_key] = {
                "epsilon": eps,
                "epsilon_str": eps_num,
                "pgd_steps": int(step_i),
                "pgd_alpha": round(float(alpha_i), 6),
                "mAP@50": round(map50, 2),
                "mAP@50:95": round(map95, 2),
                "mean_per_image_ap50": round(mean_ap_i, 2),
                "relative_drop_pct": round(rel_drop, 2),
                "mean_evicted_ratio": round(mean_evict, 4) if not np.isnan(mean_evict) else None,
                "unweighted_turnover_pct": round(mean_evict * 100.0, 2) if not np.isnan(mean_evict) else None,
                "conf_weighted_turnover_pct": round(mean_conf_turn, 2) if not np.isnan(mean_conf_turn) else None,
                "dcg_rank_weighted_turnover_pct": round(mean_dcg_turn, 2) if not np.isnan(mean_dcg_turn) else None,
                "top25_evicted_from_nq_pct": round(mean_top25_evict, 2) if not np.isnan(mean_top25_evict) else None,
                "evicted_top15_pct": round(mean_evict15, 2) if not np.isnan(mean_evict15) else None,
                "gt_cov_iou30_pct": round(mean_cov_iou30, 2) if not np.isnan(mean_cov_iou30) else None,
                "gt_cov_center_pct": round(mean_cov_center, 2) if not np.isnan(mean_cov_center) else None,
                "post_encoder_cosine": round(mean_post_cos, 4) if not np.isnan(mean_post_cos) else None,
                "pre_decoder_cosine": round(mean_pre_cos, 4) if not np.isnan(mean_pre_cos) else None,
                "decoder_conf_drop": round(mean_dec_conf_drop, 4) if not np.isnan(mean_dec_conf_drop) else None,
                "decoder_box_drift": round(mean_dec_box_drift, 4) if not np.isnan(mean_dec_box_drift) else None,
            }

            all_points_for_corr.append({
                "attack": atk,
                "eps_int": eps_int,
                "is_adversarial": bool(atk != "gaussian_noise"),
                "mAP50": map50,
                "map50_drop": clean_map50 - map50,
                "top300_turnover": mean_evict * 100.0 if not np.isnan(mean_evict) else float("nan"),
                "conf_weighted_turnover": mean_conf_turn,
                "dcg_rank_weighted_turnover": mean_dcg_turn,
                "top25_evicted": mean_top25_evict,
                "evicted_top15": mean_evict15,
                "gt_cov_iou30": mean_cov_iou30,
                "post_enc_cos": mean_post_cos,
                "pre_dec_cos": mean_pre_cos,
                "dec_conf_drop": mean_dec_conf_drop,
                "dec_box_drift": mean_dec_box_drift,
            })

            raw_rows.append([
                atk,
                eps_num,
                f"{eps:.6f}",
                str(step_i),
                f"{map50:.6f}",
                f"{map95:.6f}",
                f"{rel_drop:.2f}",
                f"{mean_evict:.4f}" if not np.isnan(mean_evict) else "nan",
                f"{mean_conf_turn:.2f}" if not np.isnan(mean_conf_turn) else "nan",
                f"{mean_dcg_turn:.2f}" if not np.isnan(mean_dcg_turn) else "nan",
                f"{mean_top25_evict:.2f}" if not np.isnan(mean_top25_evict) else "nan",
                f"{mean_evict15:.2f}" if not np.isnan(mean_evict15) else "nan",
                f"{mean_cov_iou30:.2f}" if not np.isnan(mean_cov_iou30) else "nan",
                f"{mean_post_cos:.4f}" if not np.isnan(mean_post_cos) else "nan",
                f"{mean_pre_cos:.4f}" if not np.isnan(mean_pre_cos) else "nan",
                f"{mean_dec_conf_drop:.4f}" if not np.isnan(mean_dec_conf_drop) else "nan",
                f"{mean_dec_box_drift:.4f}" if not np.isnan(mean_dec_box_drift) else "nan",
                f"{mean_ap_i:.4f}",
            ])

            print(
                f"       {atk.upper():15s}: mAP@50 = {map50:5.2f}% (-{rel_drop:5.1f}%)"
                + (f" | Turn300: {mean_evict*100:5.1f}%" if not np.isnan(mean_evict) else "")
                + (f" | DCG-Turn: {mean_dcg_turn:5.1f}%" if not np.isnan(mean_dcg_turn) else "")
                + (f" | PostCos: {mean_post_cos:.3f}" if not np.isnan(mean_post_cos) else "")
                + (f" | DecDrift: {mean_dec_box_drift:.3f}" if not np.isnan(mean_dec_box_drift) else "")
            )

    raw_csv_dir = get_raw_csv_dir()
    raw_csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_csv_dir / "matched_budget_sweep_raw.csv"
    csv_header = [
        "attack", "epsilon_label", "epsilon_val", "pgd_steps", "mAP50", "mAP50_95",
        "relative_drop_pct", "mean_evicted_ratio",
        "conf_weighted_turnover_pct", "dcg_rank_weighted_turnover_pct", "top25_evicted_from_nq_pct",
        "evicted_top15_pct", "gt_cov_iou30_pct", "post_encoder_cosine", "pre_decoder_cosine",
        "decoder_conf_drop", "decoder_box_drift", "mean_per_image_ap50",
    ]
    write_csv_rows(csv_path, csv_header, raw_rows)
    print(f"\n>>> Đã ghi nhận số liệu quét ngân sách: {csv_path}")

    if audit_logger is not None:
        for r in raw_rows:
            audit_logger.write_audit_record({
                "record_type": "SWEEP_EVAL",
                "attack": r[0],
                "epsilon_label": r[1],
                "epsilon_val": float(r[2]),
                "pgd_steps": int(r[3]),
                "mAP50": float(r[4]),
                "mAP50_95": float(r[5]),
                "relative_drop_pct": float(r[6]),
                "mean_evicted_ratio": float(r[7]) if r[7] != "nan" else 0.0,
            })

    def _build_corr_block(pts: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n_points": len(pts),
            "mAP50_vs_neg_top300_turnover": _compute_rank_correlation([p["mAP50"] for p in pts], [-p["top300_turnover"] for p in pts]),
            "mAP50_vs_neg_conf_weighted_turnover": _compute_rank_correlation([p["mAP50"] for p in pts], [-p["conf_weighted_turnover"] for p in pts]),
            "mAP50_vs_neg_dcg_rank_weighted_turnover": _compute_rank_correlation([p["mAP50"] for p in pts], [-p["dcg_rank_weighted_turnover"] for p in pts]),
            "mAP50_vs_neg_top25_evicted": _compute_rank_correlation([p["mAP50"] for p in pts], [-p["top25_evicted"] for p in pts]),
            "mAP50_vs_neg_evicted_top15": _compute_rank_correlation([p["mAP50"] for p in pts], [-p["evicted_top15"] for p in pts]),
            "mAP50_vs_gt_cov_iou30": _compute_rank_correlation([p["mAP50"] for p in pts], [p["gt_cov_iou30"] for p in pts]),
            "mAP50_vs_post_encoder_cosine": _compute_rank_correlation([p["mAP50"] for p in pts], [p["post_enc_cos"] for p in pts]),
            "mAP50_vs_pre_decoder_cosine": _compute_rank_correlation([p["mAP50"] for p in pts], [p["pre_dec_cos"] for p in pts]),
        }

    adv_only_pts = [pt for pt in all_points_for_corr if pt["is_adversarial"]]
    nonfloor_pts = [pt for pt in all_points_for_corr if pt["mAP50"] >= 5.0]
    unsaturated_pts = [pt for pt in adv_only_pts if 10.0 <= pt["mAP50"] <= max(12.0, clean_map50 - 2.0)]

    per_eps_cross_attack: Dict[str, Any] = {}
    for eps in eps_list:
        e_i = int(round(eps * 255.0))
        pts_e_adv = [pt for pt in adv_only_pts if pt["eps_int"] == e_i]
        pts_e_all = [pt for pt in all_points_for_corr if pt["eps_int"] == e_i]
        per_eps_cross_attack[f"eps_{e_i}"] = {
            "adversarial_families_only": _build_corr_block(pts_e_adv),
            "including_gaussian_control": _build_corr_block(pts_e_all),
        }

    within_cluster_corrs = {
        "mild_regime_map_ge_35pct": _build_corr_block([p for p in all_points_for_corr if p["mAP50"] >= 35.0]),
        "intermediate_regime_10_to_35pct": _build_corr_block([p for p in all_points_for_corr if 10.0 <= p["mAP50"] < 35.0]),
        "near_floor_regime_lt_10pct": _build_corr_block([p for p in all_points_for_corr if p["mAP50"] < 10.0]),
    }

    # Hồi quy chẩn đoán 2 tầng Encoder + Decoder cấp điều kiện (Condition-Level LOO-CV)
    y_cond = np.array([p["map50_drop"] for p in all_points_for_corr], dtype=np.float64)
    two_stage_condition_models = {
        "unweighted_turnover_only": fit_ols_with_cv(
            np.array([[p["top300_turnover"]] for p in all_points_for_corr]),
            y_cond,
            ["top300_turnover"],
            cv_mode="loo",
        ),
        "rank_weighted_turnover_only": fit_ols_with_cv(
            np.array([[p["dcg_rank_weighted_turnover"], p["conf_weighted_turnover"]] for p in all_points_for_corr]),
            y_cond,
            ["dcg_rank_weighted_turnover", "conf_weighted_turnover"],
            cv_mode="loo",
        ),
        "encoder_memory_only": fit_ols_with_cv(
            np.array([[1.0 - p["post_enc_cos"], 1.0 - p["pre_dec_cos"]] for p in all_points_for_corr]),
            y_cond,
            ["1_minus_post_enc_cos", "1_minus_pre_dec_cos"],
            cv_mode="loo",
        ),
        "decoder_output_only": fit_ols_with_cv(
            np.array([[p["dec_conf_drop"], p["dec_box_drift"]] for p in all_points_for_corr]),
            y_cond,
            ["decoder_conf_drop", "decoder_box_drift"],
            cv_mode="loo",
        ),
        "joint_two_stage_encoder_plus_decoder": fit_ols_with_cv(
            np.array([
                [1.0 - p["post_enc_cos"], p["dcg_rank_weighted_turnover"], p["dec_conf_drop"], p["dec_box_drift"]]
                for p in all_points_for_corr
            ]),
            y_cond,
            ["1_minus_post_enc_cos", "dcg_rank_weighted_turnover", "decoder_conf_drop", "decoder_box_drift"],
            cv_mode="loo",
        ),
    }

    # Hồi quy chẩn đoán 2 tầng cấp từng ảnh (Per-Image 5-Fold CV)
    per_image_two_stage_models: Dict[str, Any] = {}
    if len(per_image_regression_records) >= 15:
        y_img = np.array([r["ap50_drop"] for r in per_image_regression_records], dtype=np.float64)
        # Nhóm theo ảnh: mọi cặp ảnh–attack (nhiều attack x 2 mức eps) của cùng ảnh nằm chung 1 fold
        img_groups = np.array([r["image_index"] for r in per_image_regression_records], dtype=np.int64)
        per_image_two_stage_models = {
            "n_image_attack_pairs": len(per_image_regression_records),
            "unweighted_turnover_only": fit_ols_with_cv(
                np.array([[r["unweighted_turnover"]] for r in per_image_regression_records]),
                y_img,
                ["unweighted_turnover"],
                cv_mode="kfold",
                groups=img_groups,
            ),
            "dcg_weighted_turnover_only": fit_ols_with_cv(
                np.array([[r["dcg_turnover"]] for r in per_image_regression_records]),
                y_img,
                ["dcg_turnover"],
                cv_mode="kfold",
                groups=img_groups,
            ),
            "encoder_memory_only": fit_ols_with_cv(
                np.array([[r["enc_mem_drift"]] for r in per_image_regression_records]),
                y_img,
                ["enc_mem_drift"],
                cv_mode="kfold",
                groups=img_groups,
            ),
            "decoder_output_only": fit_ols_with_cv(
                np.array([[r["dec_conf_drop"], r["dec_box_drift"]] for r in per_image_regression_records]),
                y_img,
                ["dec_conf_drop", "dec_box_drift"],
                cv_mode="kfold",
                groups=img_groups,
            ),
            "joint_two_stage_encoder_plus_decoder": fit_ols_with_cv(
                np.array([
                    [r["enc_mem_drift"], r["dcg_turnover"], r["dec_conf_drop"], r["dec_box_drift"]]
                    for r in per_image_regression_records
                ]),
                y_img,
                ["enc_mem_drift", "dcg_turnover", "dec_conf_drop", "dec_box_drift"],
                cv_mode="kfold",
                groups=img_groups,
            ),
        }

    # Đối chiếu tự động với pycocotools.cocoeval.COCOeval chính thức
    pycocotools_parity: Dict[str, Any] = {}
    for p_label, p_preds in parity_preds_store.items():
        pycocotools_parity[p_label] = evaluate_coco_with_pycocotools(
            p_preds,
            gt_list,
            canvas_size=float(get_img_size()),
        )

    summary_json_dir = get_summary_json_dir()
    summary_json_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "experiment": "Official pycocotools COCOeval Parity Verification",
            "model": getattr(wrapper, "pretrained_model_name", None) or resolve_model_name(),
            "n_images": n_eval,
            "comparisons": pycocotools_parity,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        summary_json_dir / "pycocotools_parity_summary.json",
    )

    final_output = {
        "experiment": "Table 9 & Multi-Family Unsaturated Diagnostic Sweep",
        "n_images": n_eval,
        "model": getattr(wrapper, "pretrained_model_name", None) or resolve_model_name(),
        "device": str(device),
        "pgd_schedule_policy": "legacy_truncated_low_eps" if use_legacy_trunc else f"fixed_T_{eff_pgd_steps}_across_all_epsilons",
        "attack_families": attacks_list,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "clean_baseline": {
            "mAP@50": round(clean_map50, 2),
            "mAP@50:95": round(clean_map95, 2),
        },
        "pycocotools_parity": pycocotools_parity,
        "sweep_results": sweep_results,
        "dose_response_correlations": {
            "all_conditions": _build_corr_block(all_points_for_corr),
            "adversarial_families_only": _build_corr_block(adv_only_pts),
            "non_floor_map_ge_5pct": _build_corr_block(nonfloor_pts),
            "unsaturated_regime_10_to_clean_minus_2pct": _build_corr_block(unsaturated_pts),
            "per_epsilon_cross_attack": per_eps_cross_attack,
            "within_cluster_regimes": within_cluster_corrs,
        },
        "two_stage_diagnostic_regression": {
            "condition_level_loo_cv": two_stage_condition_models,
            "per_image_5fold_cv": per_image_two_stage_models,
        },
    }
    json_path = summary_json_dir / "matched_budget_sweep.json"
    save_json(final_output, json_path)
    save_json(final_output, summary_json_dir / "matched_budget_results.json")
    print(f">>> Đã lưu tổng hợp JSON Multi-Family Matched-Budget Sweep: {json_path}")

    # Tự động vẽ đồ thị gộp nhóm theo từng họ attack (Dose-Response + Metric Correlation)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from paper_1_aqsm_mechanism.experiments.config import get_fig_dir

        fig_out_dir = get_fig_dir()
        fig_out_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=200)
        eps_axis_vals = [round(e * 255.0, 2) for e in eps_list]
        for atk in attacks_list:
            xs_e, ys_map, ys_cos, ys_turn = [], [], [], []
            for eps in eps_list:
                ev255 = float(eps * 255.0)
                elbl = str(int(round(ev255))) if abs(ev255 - round(ev255)) < 1e-5 else f"{ev255:g}"
                ek = f"eps_{elbl}"
                row = sweep_results.get(atk, {}).get(ek)
                if row:
                    xs_e.append(ev255)
                    ys_map.append(float(row.get("mAP@50") or 0.0))
                    cos_v = row.get("post_encoder_cosine")
                    ys_cos.append(float(cos_v) if cos_v is not None else 1.0)
                    turn_v = row.get("conf_weighted_turnover_pct")
                    if turn_v is None:
                        turn_v = row.get("unweighted_turnover_pct")
                    ys_turn.append(float(turn_v) if turn_v is not None else 0.0)
            if xs_e:
                axes[0].plot(xs_e, ys_map, marker="o", linewidth=1.8, label=atk)
                axes[1].plot(ys_cos, ys_map, marker="s", linewidth=1.6, label=atk)
                axes[2].plot(ys_turn, ys_map, marker="^", linewidth=1.6, label=atk)

        axes[0].axhline(clean_map50, linestyle="--", color="gray", linewidth=1.2, label="Clean")
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(eps_axis_vals)
        axes[0].set_xticklabels([f"{v:g}" for v in eps_axis_vals])
        axes[0].set_xlabel(r"$\epsilon$ (/255)")
        axes[0].set_ylabel("mAP@50 (%)")
        axes[0].set_title(f"Dose-Response by Attack Family (N={n_eval}, T={eff_pgd_steps})")
        axes[0].grid(True, alpha=0.3)

        axes[1].set_xlabel("Post-Encoder Memory Cosine")
        axes[1].set_ylabel("mAP@50 (%)")
        axes[1].set_title("mAP@50 vs. Encoder Memory Cosine")
        axes[1].grid(True, alpha=0.3)

        axes[2].set_xlabel("Query Selection Turnover (%)")
        axes[2].set_ylabel("mAP@50 (%)")
        axes[2].set_title("mAP@50 vs. Query Selection Turnover")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=7.5, loc="best", ncol=2)

        plt.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_out_dir / f"fig_sweep_family_correlation.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f">>> Đã xuất đồ thị gộp họ attack: {fig_out_dir / 'fig_sweep_family_correlation.pdf'}")
    except Exception as plot_exc:
        print(f"[Ghi chú] Không thể vẽ đồ thị sweep tự động: {plot_exc}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return final_output


def main():
    parser = create_base_parser("Multi-Family Matched-Budget Perturbation Sweep (Table 9)", task_name="Task 5")
    parser.add_argument("--epsilons", type=str, default="0.5,1,2,4,8,16", help="Danh sách epsilon /255 (mặc định: '0.5,1,2,4,8,16' bao phủ cả vùng chưa bão hòa)")
    parser.add_argument("--fig_dir", type=str, default=None, help="Thư mục lưu đồ thị gộp họ tấn công (mặc định theo cấu hình)")
    parser.add_argument("--sweep_max_samples", type=int, default=None, help="Giới hạn số ảnh riêng cho sweep (vd: 500 theo góp ý phản biện)")
    parser.add_argument("--pgd_steps", type=int, default=None, help="Số bước lặp PGD cho sweep (vd: 20)")
    parser.add_argument("--full_dose_response", action="store_true", default=True, help="Giữ tương thích CLI: quét đầy đủ eps in {0.5,1,2,4,8,16}/255")
    parser.add_argument("--core_attacks_only", action="store_true", default=False, help="Chỉ chạy 3 đòn gốc (aqsm,vanishing,taskpgd) thay vì đủ 8 họ + nhiễu Gauss")
    parser.add_argument("--extra_attacks", type=str, default="", help="Bổ sung thêm tên tấn công tùy chọn")
    args = parser.parse_args()

    chosen_model = resolve_model_name(getattr(args, "model", None))
    update_experiment_paths(
        folder_image=args.folder_image,
        annotations=args.annotations,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        fig_dir=args.fig_dir,
        model=chosen_model,
    )

    configure_cpu_threads(args.threads)
    hw_info = detect_hardware_environment(preferred_device=args.device)
    device = get_device(preferred=args.device)
    batch_size = args.batch_size if args.batch_size is not None else hw_info["recommended_batch_size"]

    audit_logger = ExperimentAuditLogger(task_name="task5_matched_sweep")

    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()

    effective_sweep_n = args.sweep_max_samples if args.sweep_max_samples is not None else args.max_samples
    dataset = FlexibleCOCODataset(
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        img_size=get_img_size(),
        id2label=wrapper.model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=effective_sweep_n,
    )

    clean_imgs = dataset.tensors
    gt_list = dataset.gt_list
    image_ids = dataset.image_ids

    eps_floats = [float(e.strip()) / 255.0 for e in args.epsilons.split(",") if e.strip()]
    base_attacks = ["aqsm", "vanishing", "taskpgd"] if args.core_attacks_only else list(CANONICAL_MULTI_FAMILY_ATTACKS)
    for ext in [a.strip() for a in args.extra_attacks.split(",") if a.strip()]:
        if ext not in base_attacks:
            base_attacks.append(ext)

    audit_logger.log_metadata({
        "folder_image": str(args.folder_image),
        "total_images": len(dataset),
        "batch_size": batch_size,
        "threads": args.threads,
        "device": str(device),
        "hardware_info": hw_info,
        "random_seed": RANDOM_SEED,
        "model_name": chosen_model,
        "epsilons": args.epsilons,
        "attacks": base_attacks,
        "max_samples": args.max_samples,
    })

    run_matched_budget_sweep(
        wrapper=wrapper,
        clean_imgs=clean_imgs,
        gt_list=gt_list,
        image_ids=image_ids,
        epsilons=eps_floats,
        batch_size=batch_size,
        cache_dir=Path(args.cache_dir),
        audit_logger=audit_logger,
        hf_labels=dataset.hf_labels,
        attacks=base_attacks,
        pgd_steps=getattr(args, "pgd_steps", None),
    )

    audit_logger.close()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("\n[HOÀN THÀNH TOÀN BỘ] Task 5: Multi-Family Matched-Budget Perturbation Sweep thành công!")


if __name__ == "__main__":
    main()
