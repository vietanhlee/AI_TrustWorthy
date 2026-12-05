# -*- coding: utf-8 -*-
"""
Phân tích hậu nghiệm Round 4 (chạy local trên CPU sau khi tải kết quả Task 12 từ Vast.ai):
  1. Mở rộng phân tích 11 họ tấn công x 6 ngân sách (330 cặp/model):
     - So sánh trực tiếp cặp ĐỒNG MỤC TIÊU (Objective-Matched): `enc_tog_vanishing` vs `tog_vanishing`
       và `dag_mislabel` trên cả 6 ngân sách eps in {0.5, 1, 2, 4, 8, 16}/255.
     - Đếm số cặp đảo thứ tự (unthresholded, margin >= 2.0 pp, và unsaturated mAP >= 5%) tách rõ:
       AQSM-involving, enc_tog_vanishing-involving, và published-only non-AQSM pairs.
  2. Hồi quy 2 tầng cấp từng ảnh trên 4 cấu hình dữ liệu:
     - Suite 1: 7 họ hoạt động gốc x eps in {4, 16}/255 (n=6,944, 496 ảnh)
     - Suite 2: Miền CHƯA BÃO HÒA eps = 0.5/255 x toàn bộ 10 họ hoạt động (n=4,960, 496 ảnh)
     - Suite 3: Toàn bộ 10 họ hoạt động x eps in {0.5, 4, 16}/255 (n=14,880, 496 ảnh)
     - Suite 4: Toàn bộ N=4,500 ảnh x 3 core attacks ở eps=16/255 (n=13,374, 4,458 ảnh)
     Mỗi suite đều tính:
       * Đa cộng tuyến: Pearson r, Spearman rho, và VIF giữa enc_mem_drift và dcg_turnover
       * OLS + ridge 1e-6 (GroupKFold theo ảnh) cho 5 tập đặc trưng
       * Mô hình phi tuyến HistGradientBoostingRegressor (GroupKFold theo ảnh)
       * Image-clustered bootstrap 1,000 lần cho R^2_cv và Delta R^2_cv (95% CI, p-value)
  3. Tổng hợp đường cong IoU-drop mở rộng Delta_IoU_ref in {0.10..0.90} (N=4,500) kèm hiệu tuyệt đối (pp)
     và paired bootstrap 95% CI.
"""

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(r"g:\Edge_Sec\paper_1_aqsm_mechanism")
OUT = ROOT / "outputs"


def fit_ols_group_cv_preds(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Tính out-of-fold predictions bằng OLS chuẩn hóa Z-score + ridge 1e-6 với GroupKFold theo ảnh."""
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    grp_folds = np.array_split(rng.permutation(uniq), n_folds)
    preds = np.zeros_like(y, dtype=np.float64)
    for gf in grp_folds:
        va_mask = np.isin(groups, gf)
        tr_mask = ~va_mask
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_va = X[va_mask]
        mu = X_tr.mean(axis=0)
        sd = np.maximum(X_tr.std(axis=0), 1e-8)
        Z_tr = np.column_stack([np.ones(X_tr.shape[0]), (X_tr - mu) / sd])
        Z_va = np.column_stack([np.ones(X_va.shape[0]), (X_va - mu) / sd])
        reg = np.eye(Z_tr.shape[1]) * 1e-6
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ y_tr)
        preds[va_mask] = Z_va @ beta
    return preds


def fit_hgb_group_cv_preds(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Tính out-of-fold predictions bằng HistGradientBoostingRegressor (phi tuyến) với GroupKFold theo ảnh."""
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    grp_folds = np.array_split(rng.permutation(uniq), n_folds)
    preds = np.zeros_like(y, dtype=np.float64)
    for gf in grp_folds:
        va_mask = np.isin(groups, gf)
        tr_mask = ~va_mask
        mdl = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=25,
            random_state=seed,
        )
        mdl.fit(X[tr_mask], y[tr_mask])
        preds[va_mask] = mdl.predict(X[va_mask])
    return preds


def r2_np(y: np.ndarray, yhat: np.ndarray) -> float:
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
) -> Dict[str, Any]:
    """Image-clustered bootstrap 1,000 lần cho R^2_cv và Delta R^2_cv = R^2(full) - R^2(base)."""
    uniq_g = np.unique(groups)
    order = np.argsort(groups)
    sorted_g = groups[order]
    splits = np.flatnonzero(np.diff(sorted_g)) + 1
    chunks = np.split(order, splits)
    g_chunks = [ch for ch in chunks]
    n_g = len(g_chunks)
    rng = np.random.RandomState(seed)

    r2_b = np.empty(n_boot, dtype=np.float64)
    r2_f = np.empty(n_boot, dtype=np.float64)
    d_b = np.empty(n_boot, dtype=np.float64)

    # Nhóm có thể có số dòng bằng nhau -> tăng tốc khi đồng đều
    lengths = {len(ch) for ch in g_chunks}
    if len(lengths) == 1:
        idx_mat = np.asarray(g_chunks, dtype=np.int64)
        for b in range(n_boot):
            rows = idx_mat[rng.randint(0, n_g, size=n_g)].ravel()
            yb = y[rows]
            ss_tot = np.sum((yb - yb.mean()) ** 2)
            rb = 1.0 - np.sum((yb - yhat_base[rows]) ** 2) / max(ss_tot, 1e-12)
            rf = 1.0 - np.sum((yb - yhat_full[rows]) ** 2) / max(ss_tot, 1e-12)
            r2_b[b], r2_f[b], d_b[b] = rb, rf, rf - rb
    else:
        for b in range(n_boot):
            sampled = rng.randint(0, n_g, size=n_g)
            rows = np.concatenate([g_chunks[i] for i in sampled])
            yb = y[rows]
            ss_tot = np.sum((yb - yb.mean()) ** 2)
            rb = 1.0 - np.sum((yb - yhat_base[rows]) ** 2) / max(ss_tot, 1e-12)
            rf = 1.0 - np.sum((yb - yhat_full[rows]) ** 2) / max(ss_tot, 1e-12)
            r2_b[b], r2_f[b], d_b[b] = rb, rf, rf - rb

    return {
        "r2_base": round(r2_np(y, yhat_base), 4),
        "r2_base_ci95": [round(float(np.percentile(r2_b, 2.5)), 4), round(float(np.percentile(r2_b, 97.5)), 4)],
        "r2_full": round(r2_np(y, yhat_full), 4),
        "r2_full_ci95": [round(float(np.percentile(r2_f, 2.5)), 4), round(float(np.percentile(r2_f, 97.5)), 4)],
        "delta_r2": round(r2_np(y, yhat_full) - r2_np(y, yhat_base), 4),
        "delta_r2_ci95": [round(float(np.percentile(d_b, 2.5)), 4), round(float(np.percentile(d_b, 97.5)), 4)],
        "p_delta_le_0": round(float(np.mean(d_b <= 0.0)), 4),
    }


def analyze_regression_df(df: pd.DataFrame, label: str) -> Dict[str, Any]:
    y = df["ap50_drop"].to_numpy(dtype=np.float64)
    groups = df["image_index"].to_numpy(dtype=np.int64)
    x_mem = df[["enc_mem_drift"]].to_numpy(dtype=np.float64)
    x_unw = df[["unweighted_turnover"]].to_numpy(dtype=np.float64)
    x_dcg = df[["dcg_turnover"]].to_numpy(dtype=np.float64)
    x_dec = df[["dec_conf_drop", "dec_box_drift"]].to_numpy(dtype=np.float64)
    x_mem_dcg = df[["enc_mem_drift", "dcg_turnover"]].to_numpy(dtype=np.float64)
    x_joint = df[["enc_mem_drift", "dcg_turnover", "dec_conf_drop", "dec_box_drift"]].to_numpy(dtype=np.float64)

    r_col, _ = pearsonr(df["enc_mem_drift"], df["dcg_turnover"])
    rho_col, _ = spearmanr(df["enc_mem_drift"], df["dcg_turnover"])
    vif_mem_dcg = 1.0 / max(1.0 - r_col ** 2, 1e-12)

    p_mem = fit_ols_group_cv_preds(x_mem, y, groups)
    p_unw = fit_ols_group_cv_preds(x_unw, y, groups)
    p_dcg = fit_ols_group_cv_preds(x_dcg, y, groups)
    p_dec = fit_ols_group_cv_preds(x_dec, y, groups)
    p_mem_dcg = fit_ols_group_cv_preds(x_mem_dcg, y, groups)
    p_joint = fit_ols_group_cv_preds(x_joint, y, groups)

    hgb_mem = fit_hgb_group_cv_preds(x_mem, y, groups)
    hgb_mem_dcg = fit_hgb_group_cv_preds(x_mem_dcg, y, groups)
    hgb_joint = fit_hgb_group_cv_preds(x_joint, y, groups)

    boot_joint_vs_mem = clustered_bootstrap_delta_r2(y, p_joint, p_mem, groups)
    boot_memdcg_vs_mem = clustered_bootstrap_delta_r2(y, p_mem_dcg, p_mem, groups)
    boot_hgb_vs_mem = clustered_bootstrap_delta_r2(y, hgb_joint, hgb_mem, groups)

    return {
        "label": label,
        "n_pairs": int(len(df)),
        "n_unique_images": int(df["image_index"].nunique()),
        "collinearity_mem_vs_dcg": {
            "pearson_r": round(float(r_col), 4),
            "spearman_rho": round(float(rho_col), 4),
            "vif": round(float(vif_mem_dcg), 2),
        },
        "ols_group_cv_r2": {
            "encoder_memory_only": round(r2_np(y, p_mem), 4),
            "unweighted_turnover_only": round(r2_np(y, p_unw), 4),
            "dcg_turnover_only": round(r2_np(y, p_dcg), 4),
            "decoder_output_only": round(r2_np(y, p_dec), 4),
            "memory_plus_dcg_turnover": round(r2_np(y, p_mem_dcg), 4),
            "joint_two_stage": round(r2_np(y, p_joint), 4),
        },
        "hgb_nonlinear_group_cv_r2": {
            "encoder_memory_only": round(r2_np(y, hgb_mem), 4),
            "memory_plus_dcg_turnover": round(r2_np(y, hgb_mem_dcg), 4),
            "joint_two_stage": round(r2_np(y, hgb_joint), 4),
        },
        "bootstrap_ols_joint_minus_mem": boot_joint_vs_mem,
        "bootstrap_ols_memdcg_minus_mem": boot_memdcg_vs_mem,
        "bootstrap_hgb_joint_minus_mem": boot_hgb_vs_mem,
    }


def analyze_11family_inversions(mb_json: Dict[str, Any], r4_json: Dict[str, Any]) -> Dict[str, Any]:
    """Phân tích đảo thứ tự trong từng ngân sách trên 11 họ hoạt động (8 cũ + 3 mới)."""
    eps_keys = [
        ("eps_0.5", "0.5/255"),
        ("eps_1", "1/255"),
        ("eps_2", "2/255"),
        ("eps_4", "4/255"),
        ("eps_8", "8/255"),
        ("eps_16", "16/255"),
    ]
    old_fams = ["aqsm", "mem_reg_aqsm", "pure_memory", "enc_attn", "vanishing", "fabrication", "taskpgd", "gaussian_noise"]
    new_fams = ["tog_vanishing", "dag_mislabel", "enc_tog_vanishing"]
    all_fams = old_fams + new_fams

    # Xây bảng (family, eps_label) -> (mAP@50, turnover, cosine, evict15)
    grid: Dict[Tuple[str, str], Dict[str, float]] = {}
    for fam in old_fams:
        for ek, elab in eps_keys:
            d = mb_json["sweep_results"][fam][ek]
            grid[(fam, elab)] = {
                "mAP@50": float(d["mAP@50"]),
                "turn": float(d["unweighted_turnover_pct"]),
                "cos": float(d["post_encoder_cosine"]),
                "evict15": float(d.get("evict_top15_pct", d.get("evicted_top15_pct", 0.0))),
            }
    for fam in new_fams:
        for _, elab in eps_keys:
            d = r4_json["published_and_objective_matched_sweep_t20"][fam][elab]
            grid[(fam, elab)] = {
                "mAP@50": float(d["mAP@50"]),
                "turn": float(d["unweighted_turnover_pct"]),
                "cos": float(d["post_encoder_cosine"]),
                "evict15": float(d.get("evict_top15_pct", d.get("evicted_top15_pct", 0.0))),
            }

    # 1. So sánh trực diện Objective-Matched: enc_tog_vanishing vs tog_vanishing & dag_mislabel
    head_to_head: Dict[str, List[Dict[str, Any]]] = {"enc_tog_vs_tog": [], "enc_tog_vs_dag": [], "enc_tog_vs_e2e": []}
    for _, elab in eps_keys:
        e = grid[("enc_tog_vanishing", elab)]
        for key, opp in [("enc_tog_vs_tog", "tog_vanishing"), ("enc_tog_vs_dag", "dag_mislabel"), ("enc_tog_vs_e2e", "taskpgd")]:
            o = grid[(opp, elab)]
            # Đảo thứ tự nếu enc_tog có mAP cao hơn opp nhưng turnover CŨNG cao hơn opp (hoặc ngược lại)
            dm = e["mAP@50"] - o["mAP@50"]
            dt = e["turn"] - o["turn"]
            dc = e["cos"] - o["cos"]
            inv_turn = (dm * dt > 0)
            inv_turn_2pp = inv_turn and (abs(dm) >= 2.0) and (abs(dt) >= 2.0)
            inv_cos = (dm * dc < 0)
            head_to_head[key].append({
                "eps": elab,
                "enc_tog_mAP": e["mAP@50"],
                "opp_mAP": o["mAP@50"],
                "enc_tog_turn": e["turn"],
                "opp_turn": o["turn"],
                "enc_tog_cos": e["cos"],
                "opp_cos": o["cos"],
                "inv_turn": inv_turn,
                "inv_turn_ge2pp": inv_turn_2pp,
                "inv_cos": inv_cos,
            })

    # 2. Đếm tất cả cặp trong 11 họ (55 cặp/budget x 6 = 330)
    counts = {
        "total_pairs": 0,
        "inv_all_unthresh": 0,
        "inv_all_ge2pp": 0,
        "inv_aqsm_ge2pp": 0,
        "pairs_aqsm": 0,
        "inv_enctog_non_aqsm_ge2pp": 0,
        "pairs_enctog_non_aqsm": 0,
        "inv_other_non_aqsm_enctog_ge2pp": 0,
        "pairs_other": 0,
        "inv_published_only_ge2pp": 0,
        "pairs_published_only": 0,
    }
    pub_set = {"tog_vanishing", "dag_mislabel", "enc_attn", "enc_tog_vanishing", "taskpgd"}
    for _, elab in eps_keys:
        for f1, f2 in combinations(all_fams, 2):
            counts["total_pairs"] += 1
            d1, d2 = grid[(f1, elab)], grid[(f2, elab)]
            dm = d1["mAP@50"] - d2["mAP@50"]
            dt = d1["turn"] - d2["turn"]
            inv_u = (dm * dt > 0)
            inv_2 = inv_u and (abs(dm) >= 2.0) and (abs(dt) >= 2.0)
            if inv_u:
                counts["inv_all_unthresh"] += 1
            if inv_2:
                counts["inv_all_ge2pp"] += 1

            has_aqsm = ("aqsm" in (f1, f2))
            has_enctog = ("enc_tog_vanishing" in (f1, f2))
            if has_aqsm:
                counts["pairs_aqsm"] += 1
                if inv_2:
                    counts["inv_aqsm_ge2pp"] += 1
            elif has_enctog:
                counts["pairs_enctog_non_aqsm"] += 1
                if inv_2:
                    counts["inv_enctog_non_aqsm_ge2pp"] += 1
            else:
                counts["pairs_other"] += 1
                if inv_2:
                    counts["inv_other_non_aqsm_enctog_ge2pp"] += 1

            if f1 in pub_set and f2 in pub_set:
                counts["pairs_published_only"] += 1
                if inv_2:
                    counts["inv_published_only_ge2pp"] += 1

    # 3. Tương quan trên 60 điểm đối kháng (10 họ đối kháng x 6 ngân sách, bỏ Gaussian)
    adv_fams = [f for f in all_fams if f != "gaussian_noise"]
    pts = []
    for fam in adv_fams:
        for _, elab in eps_keys:
            d = grid[(fam, elab)]
            pts.append({"family": fam, "eps": elab, **d})
    df_pts = pd.DataFrame(pts)
    rho_turn = float(spearmanr(df_pts["turn"], df_pts["mAP@50"]).statistic)
    rho_cos = float(spearmanr(df_pts["cos"], df_pts["mAP@50"]).statistic)

    # Fixed-effects partial Spearman controlling for BOTH family and eps
    def _fe_partial_spearman(df_in: pd.DataFrame, xcol: str, ycol: str) -> float:
        rx = df_in[xcol].rank().to_numpy(dtype=np.float64)
        ry = df_in[ycol].rank().to_numpy(dtype=np.float64)
        D = pd.get_dummies(df_in[["family", "eps"]], drop_first=True, dtype=float).to_numpy()
        D = np.column_stack([np.ones(len(df_in)), D])
        bx, *_ = np.linalg.lstsq(D, rx, rcond=None)
        by, *_ = np.linalg.lstsq(D, ry, rcond=None)
        ex = rx - D @ bx
        ey = ry - D @ by
        return float(pearsonr(ex, ey).statistic)

    return {
        "counts_11_families_330_pairs": counts,
        "head_to_head_objective_matched": head_to_head,
        "adv_60pt_correlations": {
            "n_points": int(len(df_pts)),
            "spearman_turn_vs_map": round(rho_turn, 4),
            "spearman_cos_vs_map": round(rho_cos, 4),
            "fe_partial_spearman_turn": round(_fe_partial_spearman(df_pts, "turn", "mAP@50"), 4),
            "fe_partial_spearman_cos": round(_fe_partial_spearman(df_pts, "cos", "mAP@50"), 4),
        },
    }


def main() -> None:
    report: Dict[str, Any] = {}
    for mkey, sdir, raw_sub in [
        ("r18", OUT / "summary_json_r18", OUT / "raw_csv"),
        ("r50", OUT / "summary_json_r50", OUT / "r50_artifacts" / "raw_csv"),
    ]:
        r4_path = sdir / f"round4_upgrades_{mkey}.json"
        csv_path = OUT / "raw_csv" / f"per_image_regression_{mkey}_r4.csv"
        if not r4_path.exists() or not csv_path.exists():
            print(f"[SKIP] Missing {r4_path} or {csv_path}")
            continue

        mb_json = json.loads((sdir / "matched_budget_results.json").read_text(encoding="utf-8"))
        r4_json = json.loads(r4_path.read_text(encoding="utf-8"))
        df_reg = pd.read_csv(csv_path)

        inv_res = analyze_11family_inversions(mb_json, r4_json)

        old_7 = ["aqsm", "mem_reg_aqsm", "pure_memory", "enc_attn", "vanishing", "fabrication", "taskpgd"]
        df_s1 = df_reg[df_reg["attack"].isin(old_7) & df_reg["eps_255"].isin([4.0, 16.0])].copy()
        df_s2 = df_reg[df_reg["eps_255"] == 0.5].copy()
        df_s3 = df_reg.copy()

        reg_suites = {
            "suite1_7fam_eps4_16": analyze_regression_df(df_s1, "7 original active families x eps in {4,16}/255"),
            "suite2_10fam_eps05_unsaturated": analyze_regression_df(df_s2, "10 active families x unsaturated eps=0.5/255"),
            "suite3_10fam_eps05_4_16": analyze_regression_df(df_s3, "10 active families x eps in {0.5,4,16}/255"),
        }

        report[mkey] = {
            "inversions_11fam": inv_res,
            "regression_suites": reg_suites,
            "extended_iou_n4500": r4_json.get("extended_iou_matched_sweep_n4500", {}),
        }

    out_path = OUT / "summary_json_r18" / "round4_posthoc_summary.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "summary_json_r50" / "round4_posthoc_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved combined R18+R50 Round-4 posthoc summary to {out_path}")


if __name__ == "__main__":
    main()
