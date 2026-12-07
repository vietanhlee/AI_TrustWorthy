"""
Phân tích hậu nghiệm bổ sung (Round 8) hoàn toàn từ các file CSV/JSON thực nghiệm có sẵn trên CPU:
1. Hồi quy phi tuyến HistGradientBoosting (HGB) riêng rẽ hai chiều:
   HGB(Mem), HGB(Turn), HGB(Mem+Turn), HGB(Clean), HGB(Cl+Mem), HGB(Cl+Turn), HGB(Cl+M+T), HGB(Cl+Joint)
   nhằm kiểm định liệu kết luận không cộng thêm giá trị dự báo có giữ nguyên trong mô hình phi tuyến hay không.
2. So sánh công bằng tỷ lệ nghịch đảo (Inversion) không lệch đơn vị giữa:
   - Unweighted Top-300 Turnover
   - DCG Rank-Weighted Turnover
   - Top-15 Clean-Proxy Eviction
   - Post-Encoder Cosine Drift (1 - cos)
   bằng kiểm định Paired Per-Image Bootstrap (1,000 lần, không phụ thuộc ngưỡng đơn vị cố định) trên toàn bộ 108 cặp tấn công (36 cặp x 3 mức epsilon in {0.5, 4, 16}/255).
3. Phân rã độ trễ thực tế từng thành phần (backbone, encoder, selection, decoder) từ latency_profiler_raw.csv.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

REPO = Path("g:/Edge_Sec")
OUT_JSON = REPO / "paper_1_aqsm_mechanism/outputs/summary_json/round8_posthoc_diagnostics.json"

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


def hgb_group_cv_r2(df: pd.DataFrame, feat_cols: List[str], target_col: str = "ap50_drop") -> float:
    """Tính out-of-sample R^2_cv bằng 5-fold GroupKFold theo image_id cho HistGradientBoosting."""
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=np.float64)
    groups = df["image_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    preds = np.empty_like(y)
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


def run_hgb_bidirectional(csv_path: Path) -> Dict[str, Dict[str, float]]:
    """Chạy HGB hai chiều cho cả cố định eps=0.5/255 và đa ngân sách {0.5, 4, 16}/255."""
    df = pd.read_csv(csv_path).dropna(subset=["ap50_drop", "post_encoder_cosine", "dcg_turnover", "clean_ap50"]).copy()
    df["mem_drift"] = 1.0 - df["post_encoder_cosine"]
    extra_cols = [c for c in ["evict_top15_pct", "unweighted_turnover", "dec_conf_drop", "dec_box_drift"] if c in df.columns]

    results: Dict[str, Dict[str, float]] = {}
    for label, sub in [("eps_0.5", df[df["eps_255"] == 0.5]), ("multi_eps", df)]:
        sub = sub.copy()
        r_mem = hgb_group_cv_r2(sub, ["mem_drift"])
        r_turn = hgb_group_cv_r2(sub, ["dcg_turnover"])
        r_mt = hgb_group_cv_r2(sub, ["mem_drift", "dcg_turnover"])
        r_cl = hgb_group_cv_r2(sub, ["clean_ap50"])
        r_cl_m = hgb_group_cv_r2(sub, ["clean_ap50", "mem_drift"])
        r_cl_t = hgb_group_cv_r2(sub, ["clean_ap50", "dcg_turnover"])
        r_cl_mt = hgb_group_cv_r2(sub, ["clean_ap50", "mem_drift", "dcg_turnover"])
        joint_cols = ["clean_ap50", "mem_drift", "dcg_turnover"] + extra_cols
        r_cl_j = hgb_group_cv_r2(sub, joint_cols)
        results[label] = {
            "n_rows": int(len(sub)),
            "n_imgs": int(sub["image_id"].nunique()),
            "hgb_mem": round(r_mem, 4),
            "hgb_turn": round(r_turn, 4),
            "hgb_m_t": round(r_mt, 4),
            "delta_t_given_m": round(r_mt - r_mem, 4),
            "delta_m_given_t": round(r_mt - r_turn, 4),
            "hgb_clean": round(r_cl, 4),
            "hgb_cl_mem": round(r_cl_m, 4),
            "hgb_cl_turn": round(r_cl_t, 4),
            "hgb_cl_mt": round(r_cl_mt, 4),
            "delta_cl_t_given_m": round(r_cl_mt - r_cl_m, 4),
            "delta_cl_m_given_t": round(r_cl_mt - r_cl_t, 4),
            "hgb_cl_joint": round(r_cl_j, 4),
        }
    return results


def run_fair_paired_bootstrap_inversions(csv_path: Path, n_boot: int = 1000, seed: int = 42) -> Dict[str, Dict[str, int]]:
    """
    So sánh tỷ lệ nghịch đảo hoàn toàn không phụ thuộc đơn vị/ngưỡng cố định bằng paired per-image bootstrap
    cho 4 thước đo: Unweighted Turnover, DCG Turnover, Top-15 Eviction, và Post-Encoder Cosine Drift (1 - cos).
    Quy ước: metric cao hơn dự báo tấn công mạnh hơn (AP_adv thấp hơn);
    nghịch đảo có ý nghĩa khi 95% CI của (AP_a - AP_b) và 95% CI của (M_a - M_b) đều loại trừ 0 và CÙNG DẤU.
    """
    df = pd.read_csv(csv_path).dropna(subset=["adv_ap50", "unweighted_turnover", "dcg_turnover", "evict_top15_pct", "post_encoder_cosine"]).copy()
    df["mem_drift"] = 1.0 - df["post_encoder_cosine"]
    df = df[df["attack"].isin(ATTACK_9)].copy()

    rng = np.random.default_rng(seed)
    metrics = ["unweighted_turnover", "dcg_turnover", "evict_top15_pct", "mem_drift"]
    summary: Dict[str, Dict[str, int]] = {
        m: {"inverted": 0, "concordant": 0, "ambiguous": 0, "total": 0} for m in metrics
    }
    tog_dag_detail: Dict[str, Dict[str, dict]] = {m: {} for m in metrics}

    for eps_val in sorted(df["eps_255"].unique()):
        sub = df[df["eps_255"] == eps_val]
        piv_ap = sub.pivot(index="image_id", columns="attack", values="adv_ap50").dropna()
        n_img = len(piv_ap)
        idx = rng.integers(0, n_img, size=(n_boot, n_img))

        piv_m = {m: sub.pivot(index="image_id", columns="attack", values=m).loc[piv_ap.index] for m in metrics}

        for a, b in combinations(ATTACK_9, 2):
            if a not in piv_ap.columns or b not in piv_ap.columns:
                continue
            d_ap = (piv_ap[a].to_numpy() - piv_ap[b].to_numpy())
            b_ap = d_ap[idx].mean(axis=1)
            ap_lo, ap_hi = float(np.percentile(b_ap, 2.5)), float(np.percentile(b_ap, 97.5))
            ap_sign = 1 if ap_lo > 0 else (-1 if ap_hi < 0 else 0)

            for m in metrics:
                d_m = (piv_m[m][a].to_numpy() - piv_m[m][b].to_numpy())
                b_m = d_m[idx].mean(axis=1)
                m_lo, m_hi = float(np.percentile(b_m, 2.5)), float(np.percentile(b_m, 97.5))
                m_sign = 1 if m_lo > 0 else (-1 if m_hi < 0 else 0)

                summary[m]["total"] += 1
                if ap_sign != 0 and m_sign != 0:
                    if ap_sign == m_sign:
                        summary[m]["inverted"] += 1
                    else:
                        summary[m]["concordant"] += 1
                else:
                    summary[m]["ambiguous"] += 1

                if {a, b} == {"tog_vanishing", "dag_mislabel"}:
                    # Đảm bảo chiều TOG - DAG
                    sgn = 1.0 if a == "tog_vanishing" else -1.0
                    tog_dag_detail[m][f"eps_{eps_val}"] = {
                        "delta_ap_mean": round(float(sgn * d_ap.mean()), 4),
                        "delta_m_mean": round(float(sgn * d_m.mean()), 4),
                        "inverted": bool(ap_sign != 0 and m_sign != 0 and ap_sign == m_sign),
                    }
    return {"counts": summary, "tog_vs_dag": tog_dag_detail}


def check_latency_breakdown() -> Dict[str, Dict[str, float]]:
    """Đọc thời gian thực thi từng thành phần encoder vs. decoder từ latency_profiler_raw.csv."""
    out: Dict[str, Dict[str, float]] = {}
    for name, p in [
        ("R18VD", REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/latency_profiler_raw.csv"),
        ("R50VD", REPO / "paper_1_aqsm_mechanism/outputs/r50_artifacts/raw_csv/latency_profiler_raw.csv"),
    ]:
        df = pd.read_csv(p)
        m = df.mean(numeric_only=True)
        pre_dec = float(m["backbone_ms"] + m["encoder_ms"] + m["selection_ms"])
        dec = float(m["decoder_ms"])
        tot = float(m["total_ms"])
        out[name] = {
            "backbone_ms": round(float(m["backbone_ms"]), 2),
            "encoder_ms": round(float(m["encoder_ms"]), 2),
            "selection_ms": round(float(m["selection_ms"]), 2),
            "pre_decoder_ms": round(pre_dec, 2),
            "pre_decoder_pct": round(100.0 * pre_dec / tot, 1),
            "decoder_ms": round(dec, 2),
            "decoder_pct": round(100.0 * dec / tot, 1),
            "total_ms": round(tot, 2),
        }
    return out


def main() -> None:
    r18_csv = REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/per_image_regression_r18_r4.csv"
    r50_csv = REPO / "paper_1_aqsm_mechanism/outputs/raw_csv/per_image_regression_r50_r4.csv"

    out = {
        "hgb_bidirectional": {
            "R18VD": run_hgb_bidirectional(r18_csv),
            "R50VD": run_hgb_bidirectional(r50_csv),
        },
        "paired_bootstrap_inversions_108_pairs": {
            "R18VD": run_fair_paired_bootstrap_inversions(r18_csv),
            "R50VD": run_fair_paired_bootstrap_inversions(r50_csv),
        },
        "latency_breakdown": check_latency_breakdown(),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
