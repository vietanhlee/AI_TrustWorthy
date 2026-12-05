# -*- coding: utf-8 -*-
"""
Phân tích hồi quy cấp từng ảnh trên toàn bộ N=4,500 ảnh (R18VD & R50VD)
từ raw CSV hiện có (encoder_query_dynamics_raw.csv + causal_anova_per_image_*.csv):
  - Image-grouped 5-fold CV (GroupKFold theo image_index)
  - Image-clustered bootstrap 1,000 lần cho R^2_cv và Delta R^2_cv (95% CI)
  - Đo đa cộng tuyến (Pearson r, Spearman rho, VIF giữa encoder memory drift và turnover)
  - Đối chiếu mô hình tuyến tính (OLS + ridge 1e-6) vs phi tuyến (HistGradientBoostingRegressor)
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

BASE = Path(r"g:\Edge_Sec\paper_1_aqsm_mechanism\outputs")


def fit_ols_group_cv_preds(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Tính out-of-fold predictions bằng OLS chuẩn hóa + ridge 1e-6 với GroupKFold theo ảnh."""
    gkf = GroupKFold(n_splits=n_folds)
    preds = np.zeros_like(y, dtype=np.float64)
    for tr, va in gkf.split(X, y, groups):
        X_tr, y_tr = X[tr], y[tr]
        X_va = X[va]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Z_tr = (X_tr - mu) / sd
        Z_va = (X_va - mu) / sd
        Z_tr_b = np.hstack([np.ones((Z_tr.shape[0], 1)), Z_tr])
        Z_va_b = np.hstack([np.ones((Z_va.shape[0], 1)), Z_va])
        reg = np.eye(Z_tr_b.shape[1]) * 1e-6
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Z_tr_b.T @ Z_tr_b + reg, Z_tr_b.T @ y_tr)
        preds[va] = Z_va_b @ beta
    return preds


def fit_hgb_group_cv_preds(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Tính out-of-fold predictions bằng HistGradientBoostingRegressor (phi tuyến) với GroupKFold."""
    gkf = GroupKFold(n_splits=n_folds)
    preds = np.zeros_like(y, dtype=np.float64)
    for tr, va in gkf.split(X, y, groups):
        model = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=30,
            random_state=42,
        )
        model.fit(X[tr], y[tr])
        preds[va] = model.predict(X[va])
    return preds


def r2_score_np(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def clustered_bootstrap_delta_r2(
    y: np.ndarray,
    yhat_full: np.ndarray,
    yhat_base: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Clustered bootstrap theo image_index trên out-of-fold predictions để ước lượng 95% CI
    cho R^2_cv(base), R^2_cv(full) và Delta R^2_cv = R^2_cv(full) - R^2_cv(base).
    """
    uniq_g = np.unique(groups)
    # Ánh xạ group -> list chỉ số hàng để lấy mẫu nhanh O(N)
    g_to_idx: Dict[int, np.ndarray] = {}
    order = np.argsort(groups)
    sorted_g = groups[order]
    splits = np.flatnonzero(np.diff(sorted_g)) + 1
    chunks = np.split(order, splits)
    for ch in chunks:
        g_to_idx[int(groups[ch[0]])] = ch

    # Ma trận số lượng dòng theo từng ảnh (mọi ảnh trong cùng tập đều có k=3 hàng)
    idx_mat = np.array([g_to_idx[int(g)] for g in uniq_g], dtype=np.int64)
    n_g = len(uniq_g)
    rng = np.random.RandomState(seed)

    r2_base_b = np.empty(n_boot, dtype=np.float64)
    r2_full_b = np.empty(n_boot, dtype=np.float64)
    delta_b = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled = rng.randint(0, n_g, size=n_g)
        rows = idx_mat[sampled].ravel()
        yb = y[rows]
        ss_tot = np.sum((yb - yb.mean()) ** 2)
        rb = 1.0 - np.sum((yb - yhat_base[rows]) ** 2) / max(ss_tot, 1e-12)
        rf = 1.0 - np.sum((yb - yhat_full[rows]) ** 2) / max(ss_tot, 1e-12)
        r2_base_b[b] = rb
        r2_full_b[b] = rf
        delta_b[b] = rf - rb

    return {
        "r2_base": r2_score_np(y, yhat_base),
        "r2_base_ci": [float(np.percentile(r2_base_b, 2.5)), float(np.percentile(r2_base_b, 97.5))],
        "r2_full": r2_score_np(y, yhat_full),
        "r2_full_ci": [float(np.percentile(r2_full_b, 2.5)), float(np.percentile(r2_full_b, 97.5))],
        "delta_r2": r2_score_np(y, yhat_full) - r2_score_np(y, yhat_base),
        "delta_ci": [float(np.percentile(delta_b, 2.5)), float(np.percentile(delta_b, 97.5))],
        "p_delta_gt_0": float(np.mean(delta_b <= 0.0)),
    }


def analyze_model(tag: str, raw_dir: Path) -> None:
    dyn = pd.read_csv(raw_dir / "encoder_query_dynamics_raw.csv")
    dfs = []
    for atk in ["aqsm", "vanishing", "taskpgd"]:
        c = pd.read_csv(raw_dir / f"causal_anova_per_image_{atk}.csv")
        c["attack"] = atk
        dfs.append(c[["attack", "image_index", "arm_A_ap50", "arm_B_ap50"]])
    ap_df = pd.concat(dfs, ignore_index=True)

    m = dyn.merge(ap_df, on=["attack", "image_index"], how="inner")
    m = m[np.isfinite(m["arm_A_ap50"]) & np.isfinite(m["arm_B_ap50"])].copy()
    m["ap50_drop"] = m["arm_A_ap50"] - m["arm_B_ap50"]
    m["mem_drift"] = 1.0 - m["cos_all"]
    m["unw_turnover"] = 100.0 - m["top300_overlap"]

    y = m["ap50_drop"].to_numpy(dtype=np.float64)
    groups = m["image_index"].to_numpy(dtype=np.int64)
    x_mem = m[["mem_drift"]].to_numpy(dtype=np.float64)
    x_turn = m[["dcg_rank_weighted_turnover_pct"]].to_numpy(dtype=np.float64)
    x_both = m[["mem_drift", "dcg_rank_weighted_turnover_pct"]].to_numpy(dtype=np.float64)
    x_all_enc = m[["mem_drift", "unw_turnover", "dcg_rank_weighted_turnover_pct", "evicted_top15", "cov_iou50_adv"]].to_numpy(dtype=np.float64)

    r_col, _ = pearsonr(m["mem_drift"], m["dcg_rank_weighted_turnover_pct"])
    rho_col, _ = spearmanr(m["mem_drift"], m["dcg_rank_weighted_turnover_pct"])
    vif = 1.0 / max(1.0 - r_col ** 2, 1e-12)

    print(f"\n================ {tag} (N_pairs={len(m)}, unique_images={m['image_index'].nunique()}) ================")
    print(f"Collinearity mem_drift vs dcg_turnover: Pearson r={r_col:.4f}, Spearman rho={rho_col:.4f}, VIF={vif:.2f}")

    p_mem = fit_ols_group_cv_preds(x_mem, y, groups)
    p_turn = fit_ols_group_cv_preds(x_turn, y, groups)
    p_both = fit_ols_group_cv_preds(x_both, y, groups)
    p_all = fit_ols_group_cv_preds(x_all_enc, y, groups)

    p_hgb_mem = fit_hgb_group_cv_preds(x_mem, y, groups)
    p_hgb_all = fit_hgb_group_cv_preds(x_all_enc, y, groups)

    print(f"  OLS GroupKFold R^2_cv: mem={r2_score_np(y, p_mem):.4f} | dcg_turn={r2_score_np(y, p_turn):.4f} | mem+dcg={r2_score_np(y, p_both):.4f} | all_enc(5)={r2_score_np(y, p_all):.4f}")
    print(f"  HGB (nonlinear) R^2_cv: mem={r2_score_np(y, p_hgb_mem):.4f} | all_enc(5)={r2_score_np(y, p_hgb_all):.4f}")

    b_both = clustered_bootstrap_delta_r2(y, p_both, p_mem, groups)
    b_all = clustered_bootstrap_delta_r2(y, p_all, p_mem, groups)
    print(f"  Bootstrap Delta R^2 (mem+dcg - mem): {b_both['delta_r2']:+.4f} 95% CI [{b_both['delta_ci'][0]:+.4f}, {b_both['delta_ci'][1]:+.4f}]")
    print(f"  Bootstrap Delta R^2 (all_enc - mem): {b_all['delta_r2']:+.4f} 95% CI [{b_all['delta_ci'][0]:+.4f}, {b_all['delta_ci'][1]:+.4f}]")


if __name__ == "__main__":
    analyze_model("RT-DETR-R18VD (N=4,500, eps=16/255, 3 core attacks)", BASE / "raw_csv")
    analyze_model("RT-DETR-R50VD (N=4,500, eps=16/255, 3 core attacks)", BASE / "r50_artifacts" / "raw_csv")
