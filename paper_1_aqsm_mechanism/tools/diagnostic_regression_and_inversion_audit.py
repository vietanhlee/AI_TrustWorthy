"""
Kiểm định chẩn đoán thống kê bổ sung (tên trung tính cho bản nộp tạp chí):
1. Hồi quy hai chiều (OLS và HGB, 5-fold GroupKFold theo ảnh) có và không có biến chỉ báo
   họ tấn công (attack-family fixed effects) trên cả mức eps=0.5/255 (FP32 liên tục)
   và mức eps=4/255 (vượt ngưỡng lượng tử hóa 8-bit 1/255).
2. Phân rã tỷ lệ nghịch đảo (Inversion) theo từng họ tấn công trong 108 cặp (N=496 ảnh)
   và kiểm định hiệu chỉnh đa so sánh Holm-Bonferroni cho toàn bộ 108 x 4 = 432 phép kiểm
   (dùng paired Wilcoxon signed-rank cho cả trục AP và trục metric).
3. Xuất artifact JSON trung tính: outputs/summary_json/inversion_and_regression_audit.json.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO = Path("g:/Edge_Sec")
OUT_JSON = REPO / "paper_1_aqsm_mechanism/outputs/summary_json/inversion_and_regression_audit.json"

ATTACK_9 = [
    "aqsm",
    "pure_memory",
    "enc_attn",
    "enc_tog_vanishing",
    "vanishing",
    "fabrication",
    "tog_vanishing",
    "dag_mislabel",
    "taskpgd",
]


def ols_group_cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Tính out-of-sample R^2_cv bằng 5-fold GroupKFold với standardized OLS (+1e-6 ridge)."""
    gkf = GroupKFold(n_splits=5)
    preds = np.empty_like(y, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        model = Ridge(alpha=1e-6)
        model.fit(Xtr, y[tr])
        preds[te] = model.predict(Xte)
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def hgb_group_cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Tính out-of-sample R^2_cv bằng 5-fold GroupKFold với HistGradientBoosting."""
    gkf = GroupKFold(n_splits=5)
    preds = np.empty_like(y, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        model = HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=30,
            random_state=42,
        )
        model.fit(X[tr], y[tr])
        preds[te] = model.predict(X[te])
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def run_attack_fe_regression(csv_path: Path) -> Dict[str, dict]:
    """Kiểm định hồi quy hai chiều có/không có attack-family fixed effects ở eps=0.5 và eps=4."""
    df = pd.read_csv(csv_path).dropna(
        subset=["ap50_drop", "post_encoder_cosine", "dcg_turnover", "clean_ap50", "attack"]
    ).copy()
    df["mem_drift"] = 1.0 - df["post_encoder_cosine"]

    out: Dict[str, dict] = {}
    for eps_val, tag in [(0.5, "eps_0.5"), (4.0, "eps_4.0")]:
        sub = df[df["eps_255"] == eps_val].copy()
        y = sub["ap50_drop"].to_numpy(dtype=np.float64)
        groups = sub["image_id"].to_numpy()
        fe = pd.get_dummies(sub["attack"], drop_first=True, dtype=float).to_numpy()
        mem = sub[["mem_drift"]].to_numpy(dtype=np.float64)
        trn = sub[["dcg_turnover"]].to_numpy(dtype=np.float64)
        cln = sub[["clean_ap50"]].to_numpy(dtype=np.float64)

        # Không có attack FE
        ols_m = ols_group_cv_r2(mem, y, groups)
        ols_t = ols_group_cv_r2(trn, y, groups)
        ols_mt = ols_group_cv_r2(np.hstack([mem, trn]), y, groups)

        # Có attack FE (loại bỏ khác biệt trung bình giữa các họ/bề mặt tấn công)
        ols_fe = ols_group_cv_r2(fe, y, groups)
        ols_fe_m = ols_group_cv_r2(np.hstack([fe, mem]), y, groups)
        ols_fe_t = ols_group_cv_r2(np.hstack([fe, trn]), y, groups)
        ols_fe_mt = ols_group_cv_r2(np.hstack([fe, mem, trn]), y, groups)

        # Có attack FE + clean AP
        ols_fe_cl = ols_group_cv_r2(np.hstack([fe, cln]), y, groups)
        ols_fe_cl_m = ols_group_cv_r2(np.hstack([fe, cln, mem]), y, groups)
        ols_fe_cl_t = ols_group_cv_r2(np.hstack([fe, cln, trn]), y, groups)
        ols_fe_cl_mt = ols_group_cv_r2(np.hstack([fe, cln, mem, trn]), y, groups)

        # HGB với attack FE + clean AP
        hgb_fe_cl_m = hgb_group_cv_r2(np.hstack([fe, cln, mem]), y, groups)
        hgb_fe_cl_t = hgb_group_cv_r2(np.hstack([fe, cln, trn]), y, groups)
        hgb_fe_cl_mt = hgb_group_cv_r2(np.hstack([fe, cln, mem, trn]), y, groups)

        out[tag] = {
            "n_rows": int(len(sub)),
            "n_imgs": int(sub["image_id"].nunique()),
            "n_families": int(sub["attack"].nunique()),
            "no_fe_ols": {
                "mem": round(ols_m, 4),
                "turn": round(ols_t, 4),
                "mem_turn": round(ols_mt, 4),
                "delta_t_given_m": round(ols_mt - ols_m, 4),
                "delta_m_given_t": round(ols_mt - ols_t, 4),
            },
            "with_attack_fe_ols": {
                "fe_only": round(ols_fe, 4),
                "fe_mem": round(ols_fe_m, 4),
                "fe_turn": round(ols_fe_t, 4),
                "fe_mem_turn": round(ols_fe_mt, 4),
                "delta_t_given_fe_m": round(ols_fe_mt - ols_fe_m, 4),
                "delta_m_given_fe_t": round(ols_fe_mt - ols_fe_t, 4),
            },
            "with_attack_fe_and_clean_ols": {
                "fe_clean": round(ols_fe_cl, 4),
                "fe_clean_mem": round(ols_fe_cl_m, 4),
                "fe_clean_turn": round(ols_fe_cl_t, 4),
                "fe_clean_mem_turn": round(ols_fe_cl_mt, 4),
                "delta_t_given_fe_cl_m": round(ols_fe_cl_mt - ols_fe_cl_m, 4),
                "delta_m_given_fe_cl_t": round(ols_fe_cl_mt - ols_fe_cl_t, 4),
            },
            "with_attack_fe_and_clean_hgb": {
                "fe_clean_mem": round(hgb_fe_cl_m, 4),
                "fe_clean_turn": round(hgb_fe_cl_t, 4),
                "fe_clean_mem_turn": round(hgb_fe_cl_mt, 4),
                "delta_t_given_fe_cl_m": round(hgb_fe_cl_mt - hgb_fe_cl_m, 4),
                "delta_m_given_fe_cl_t": round(hgb_fe_cl_mt - hgb_fe_cl_t, 4),
            },
        }
    return out


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh Holm-Bonferroni chuẩn trên vector p-value."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def run_holm_and_family_breakdown(csv_path: Path) -> Dict[str, dict]:
    """
    Phân rã tỷ lệ nghịch đảo theo họ tấn công và hiệu chỉnh Holm-Bonferroni trên toàn bộ
    108 x 4 = 432 cặp phép kiểm (dùng paired Wilcoxon hai phía; một cặp được tính đảo
    có ý nghĩa sau Holm khi max(p_AP, p_metric) sau hiệu chỉnh Holm trên 432 phép < 0.05
    và dấu chênh lệch trung bình của AP và metric cùng dấu).
    """
    df = pd.read_csv(csv_path).dropna(
        subset=["adv_ap50", "unweighted_turnover", "dcg_turnover", "evict_top15_pct", "post_encoder_cosine"]
    ).copy()
    df["mem_drift"] = 1.0 - df["post_encoder_cosine"]
    df = df[df["attack"].isin(ATTACK_9)].copy()

    metrics = ["unweighted_turnover", "dcg_turnover", "evict_top15_pct", "mem_drift"]
    records = []

    for eps_val in sorted(df["eps_255"].unique()):
        sub = df[df["eps_255"] == eps_val]
        piv_ap = sub.pivot(index="image_id", columns="attack", values="adv_ap50").dropna()
        piv_m = {m: sub.pivot(index="image_id", columns="attack", values=m).loc[piv_ap.index] for m in metrics}

        for a, b in combinations(ATTACK_9, 2):
            d_ap = piv_ap[a].to_numpy() - piv_ap[b].to_numpy()
            mean_ap = float(np.mean(d_ap))
            p_ap = float(wilcoxon(d_ap, zero_method="wilcox").pvalue) if np.any(d_ap != 0) else 1.0

            for m in metrics:
                d_m = piv_m[m][a].to_numpy() - piv_m[m][b].to_numpy()
                mean_m = float(np.mean(d_m))
                p_m = float(wilcoxon(d_m, zero_method="wilcox").pvalue) if np.any(d_m != 0) else 1.0
                # Intersection-union p-value cho phát hiện cùng lúc khác 0 trên cả hai trục
                p_iu = max(p_ap, p_m)
                records.append({
                    "eps": float(eps_val),
                    "a": a,
                    "b": b,
                    "metric": m,
                    "mean_ap": mean_ap,
                    "mean_m": mean_m,
                    "p_iu": p_iu,
                    "same_sign": bool((mean_ap > 0 and mean_m > 0) or (mean_ap < 0 and mean_m < 0)),
                    "opp_sign": bool((mean_ap > 0 and mean_m < 0) or (mean_ap < 0 and mean_m > 0)),
                })

    p_arr = np.array([r["p_iu"] for r in records], dtype=np.float64)
    p_holm = holm_adjust(p_arr)
    for r, ph in zip(records, p_holm):
        r["p_holm_432"] = float(ph)
        r["sig_unadj"] = bool(r["p_iu"] < 0.05)
        r["sig_holm"] = bool(ph < 0.05)

    summary = {}
    for m in metrics:
        sub_r = [r for r in records if r["metric"] == m]
        inv_unadj = [r for r in sub_r if r["sig_unadj"] and r["same_sign"]]
        inv_holm = [r for r in sub_r if r["sig_holm"] and r["same_sign"]]
        conc_holm = [r for r in sub_r if r["sig_holm"] and r["opp_sign"]]

        # Breakdown theo từng họ (số cặp đảo có chứa họ đó trong 24 cặp của mỗi họ)
        by_fam = {}
        for fam in ATTACK_9:
            cnt = sum(1 for r in inv_holm if fam in (r["a"], r["b"]))
            by_fam[fam] = cnt
        # Đếm riêng số cặp đảo không chứa DAG và số cặp chứa DAG
        with_dag = sum(1 for r in inv_holm if "dag_mislabel" in (r["a"], r["b"]))
        without_dag = len(inv_holm) - with_dag
        with_enc_surface = sum(
            1 for r in inv_holm if any(x in ("aqsm", "enc_tog_vanishing", "enc_attn", "pure_memory") for x in (r["a"], r["b"]))
        )
        summary[m] = {
            "total_pairs": len(sub_r),
            "inverted_unadj_p05": len(inv_unadj),
            "inverted_holm_432": len(inv_holm),
            "inverted_holm_432_pct": round(100.0 * len(inv_holm) / len(sub_r), 1),
            "concordant_holm_432": len(conc_holm),
            "ambiguous_holm_432": len(sub_r) - len(inv_holm) - len(conc_holm),
            "holm_inverted_involving_dag": with_dag,
            "holm_inverted_excluding_dag": without_dag,
            "holm_inverted_involving_encoder_attack": with_enc_surface,
            "by_family_holm_counts": dict(sorted(by_fam.items(), key=lambda kv: -kv[1])),
        }
    return summary


def run_table8b_eps4_and_decoder_only(csv_path: Path) -> Dict[str, dict]:
    """
    1. Tính đầy đủ 9 cột Bảng 8B cho mức eps=4/255 (vượt ngưỡng lượng tử hóa 8-bit 1/255).
    2. Kiểm tra độ nhạy trên riêng 5 tấn công decoder/end-to-end thuần túy (loại 4 tấn công
       nhắm trực tiếp cosine/encoder logit và mem_reg_aqsm) tại eps=0.5 và eps=4.
    """
    df = pd.read_csv(csv_path).dropna(
        subset=["ap50_drop", "post_encoder_cosine", "dcg_turnover", "clean_ap50", "attack"]
    ).copy()
    df["mem_drift"] = 1.0 - df["post_encoder_cosine"]
    joint_cols = [c for c in ["clean_ap50", "mem_drift", "dcg_turnover", "dec_conf_drop", "dec_box_drift"] if c in df.columns]

    # 1) Full Table 8B row for eps=4.0
    sub4 = df[df["eps_255"] == 4.0].copy()
    y4 = sub4["ap50_drop"].to_numpy(dtype=np.float64)
    g4 = sub4["image_id"].to_numpy()
    m4 = sub4[["mem_drift"]].to_numpy(dtype=np.float64)
    t4 = sub4[["dcg_turnover"]].to_numpy(dtype=np.float64)
    c4 = sub4[["clean_ap50"]].to_numpy(dtype=np.float64)
    r4 = float(np.corrcoef(sub4["mem_drift"], sub4["dcg_turnover"])[0, 1])
    vif4 = 1.0 / (1.0 - r4 * r4)

    ols_m = ols_group_cv_r2(m4, y4, g4)
    ols_t = ols_group_cv_r2(t4, y4, g4)
    ols_mt = ols_group_cv_r2(np.hstack([m4, t4]), y4, g4)
    ols_c = ols_group_cv_r2(c4, y4, g4)
    ols_cm = ols_group_cv_r2(np.hstack([c4, m4]), y4, g4)
    ols_ct = ols_group_cv_r2(np.hstack([c4, t4]), y4, g4)
    ols_cmt = ols_group_cv_r2(np.hstack([c4, m4, t4]), y4, g4)
    hgb_cj = hgb_group_cv_r2(sub4[joint_cols].to_numpy(dtype=np.float64), y4, g4)
    hgb_m = hgb_group_cv_r2(m4, y4, g4)
    hgb_t = hgb_group_cv_r2(t4, y4, g4)
    hgb_mt = hgb_group_cv_r2(np.hstack([m4, t4]), y4, g4)

    # 2) Decoder/E2E-only 5 attacks (loại bỏ toàn bộ 5 họ encoder-side)
    dec5 = ["vanishing", "fabrication", "tog_vanishing", "dag_mislabel", "taskpgd"]
    dec_res: Dict[str, dict] = {}
    for eps_val, tag in [(0.5, "eps_0.5"), (4.0, "eps_4.0")]:
        sd = df[(df["eps_255"] == eps_val) & (df["attack"].isin(dec5))].copy()
        yd = sd["ap50_drop"].to_numpy(dtype=np.float64)
        gd = sd["image_id"].to_numpy()
        md = sd[["mem_drift"]].to_numpy(dtype=np.float64)
        td = sd[["dcg_turnover"]].to_numpy(dtype=np.float64)
        cd = sd[["clean_ap50"]].to_numpy(dtype=np.float64)
        dm = ols_group_cv_r2(md, yd, gd)
        dt = ols_group_cv_r2(td, yd, gd)
        dmt = ols_group_cv_r2(np.hstack([md, td]), yd, gd)
        dcm = ols_group_cv_r2(np.hstack([cd, md]), yd, gd)
        dct = ols_group_cv_r2(np.hstack([cd, td]), yd, gd)
        dcmt = ols_group_cv_r2(np.hstack([cd, md, td]), yd, gd)
        hm = hgb_group_cv_r2(md, yd, gd)
        ht = hgb_group_cv_r2(td, yd, gd)
        hmt = hgb_group_cv_r2(np.hstack([md, td]), yd, gd)
        dec_res[tag] = {
            "n_rows": int(len(sd)),
            "ols_mem": round(dm, 4),
            "ols_turn": round(dt, 4),
            "ols_mt": round(dmt, 4),
            "delta_t_given_m": round(dmt - dm, 4),
            "delta_m_given_t": round(dmt - dt, 4),
            "ols_cl_delta_t": round(dcmt - dcm, 4),
            "ols_cl_delta_m": round(dcmt - dct, 4),
            "hgb_mem": round(hm, 4),
            "hgb_turn": round(ht, 4),
            "hgb_mt": round(hmt, 4),
            "hgb_delta_t": round(hmt - hm, 4),
            "hgb_delta_m": round(hmt - ht, 4),
        }

    return {
        "table8b_eps_4.0": {
            "n_rows": int(len(sub4)),
            "n_imgs": int(sub4["image_id"].nunique()),
            "r": round(r4, 3),
            "vif": round(vif4, 2),
            "ols_mem": round(ols_m, 3),
            "ols_turn": round(ols_t, 3),
            "ols_mt": round(ols_mt, 3),
            "delta_t_given_m": round(ols_mt - ols_m, 3),
            "delta_m_given_t": round(ols_mt - ols_t, 3),
            "clean_only": round(ols_c, 3),
            "cl_mt": round(ols_cmt, 3),
            "cl_delta_t": round(ols_cmt - ols_cm, 3),
            "cl_delta_m": round(ols_cmt - ols_ct, 3),
            "hgb_cl_joint": round(hgb_cj, 3),
            "hgb_mem": round(hgb_m, 3),
            "hgb_turn": round(hgb_t, 3),
            "hgb_mt": round(hgb_mt, 3),
        },
        "decoder_e2e_only_5_attacks": dec_res,
    }


def run_n4500_object_aware_gt_coverage(dyn_csv: Path, anova_dir: Path) -> Dict[str, float]:
    """
    Trên N=4,500 (eps=16/255, pre-decoder source_flatten cosine), kiểm tra xem bổ sung
    metric tầng chọn có tính đến đối tượng (GT coverage: cov_iou50_drop, cov_center_drop)
    vào bên cạnh pre-decoder cosine drift và DCG turnover có tăng R^2_cv hay không.
    """
    dyn = pd.read_csv(dyn_csv)
    frames = []
    for atk in ["aqsm", "vanishing", "taskpgd"]:
        an = pd.read_csv(anova_dir / f"causal_anova_per_image_{atk}.csv")
        sub = dyn[dyn["attack"] == atk].merge(
            an[["image_id", "arm_A_ap50", "arm_B_ap50"]], on="image_id", how="inner"
        )
        frames.append(sub)
    df = pd.concat(frames, ignore_index=True).dropna(
        subset=["arm_A_ap50", "arm_B_ap50", "cos_all", "dcg_rank_weighted_turnover_pct", "cov_iou50_clean", "cov_iou50_adv", "cov_center_clean", "cov_center_adv"]
    )
    df["ap50_drop"] = df["arm_A_ap50"] - df["arm_B_ap50"]
    df["predec_drift"] = 1.0 - df["cos_all"]
    df["cov_iou50_drop"] = df["cov_iou50_clean"] - df["cov_iou50_adv"]
    df["cov_center_drop"] = df["cov_center_clean"] - df["cov_center_adv"]

    y = df["ap50_drop"].to_numpy(dtype=np.float64)
    g = df["image_id"].to_numpy()
    X_m = df[["predec_drift"]].to_numpy(dtype=np.float64)
    X_t = df[["dcg_rank_weighted_turnover_pct"]].to_numpy(dtype=np.float64)
    X_cov = df[["cov_iou50_drop", "cov_center_drop"]].to_numpy(dtype=np.float64)
    X_c = df[["arm_A_ap50"]].to_numpy(dtype=np.float64)

    return {
        "n_rows": int(len(df)),
        "ols_predec_mem": round(ols_group_cv_r2(X_m, y, g), 4),
        "ols_turn": round(ols_group_cv_r2(X_t, y, g), 4),
        "ols_gt_cov": round(ols_group_cv_r2(X_cov, y, g), 4),
        "ols_predec_mem_plus_gt_cov": round(ols_group_cv_r2(np.hstack([X_m, X_cov]), y, g), 4),
        "ols_cl_mem_turn": round(ols_group_cv_r2(np.hstack([X_c, X_m, X_t]), y, g), 4),
        "ols_cl_mem_turn_plus_gt_cov": round(ols_group_cv_r2(np.hstack([X_c, X_m, X_t, X_cov]), y, g), 4),
        "hgb_cl_mem_turn": round(hgb_group_cv_r2(np.hstack([X_c, X_m, X_t]), y, g), 4),
        "hgb_cl_mem_turn_plus_gt_cov": round(hgb_group_cv_r2(np.hstack([X_c, X_m, X_t, X_cov]), y, g), 4),
    }


def main() -> None:
    r18_csv = REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/per_image_regression_r18_r4.csv"
    r50_csv = REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/per_image_regression_r50_r4.csv"
    r18_dyn = REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/encoder_query_dynamics_raw.csv"
    r50_dyn = REPO / "paper_1_aqsm_mechanism/outputs/r50_artifacts/raw_csv/encoder_query_dynamics_raw.csv"

    out = {
        "attack_fe_regression": {
            "R18VD": run_attack_fe_regression(r18_csv),
            "R50VD": run_attack_fe_regression(r50_csv),
        },
        "table8b_eps4_and_decoder_only": {
            "R18VD": run_table8b_eps4_and_decoder_only(r18_csv),
            "R50VD": run_table8b_eps4_and_decoder_only(r50_csv),
        },
        "n4500_predecoder_and_gt_coverage": {
            "R18VD": run_n4500_object_aware_gt_coverage(r18_dyn, r18_dyn.parent),
            "R50VD": run_n4500_object_aware_gt_coverage(r50_dyn, r50_dyn.parent),
        },
        "holm_432_and_family_breakdown": {
            "R18VD": run_holm_and_family_breakdown(r18_csv),
            "R50VD": run_holm_and_family_breakdown(r50_csv),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["table8b_eps4_and_decoder_only"], indent=2))
    print(json.dumps(out["n4500_predecoder_and_gt_coverage"], indent=2))


if __name__ == "__main__":
    main()
