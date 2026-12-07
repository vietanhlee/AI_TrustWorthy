"""
Phân tích bổ sung chuẩn phản biện (Round 7 Major Revision) chạy hoàn toàn trên CPU
từ các file CSV/JSON thực nghiệm đã kiểm chứng (không tạo hay suy diễn dữ liệu mới).

Nội dung tính toán:
1. Hồi quy hai chiều (OLS Mem, OLS Turn, OLS Mem+Turn -> cả Delta(Turn|Mem) và Delta(Mem|Turn)),
   bổ sung covariate độ khó ảnh gốc AP_clean và biến liều nhiễu epsilon (trên N=496 ảnh x 10 họ
   và N=4,458 ảnh x 3 họ), kèm HGB phi tuyến dưới GroupKFold 5-fold theo ảnh.
2. Định nghĩa nghịch đảo đối xứng hai trục (|Delta mAP| >= tau_m VÀ |Delta Turn| >= tau_t),
   báo cáo tách bạch tỷ lệ Inverted / Concordant / Tie trên 216 cặp tấn công, phân rã chi tiết
   cặp Obj.-Matched Enc. BCE vs. TOG-Vanishing, và paired per-image bootstrap CI cho từng cặp.
3. Trích xuất công thức chính xác của gamma_log và kiểm tra chéo các chi tiết số liệu phụ.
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

ROOT = Path("g:/Edge_Sec/paper_1_aqsm_mechanism")
OUT = ROOT / "outputs"
SAVE_PATH = OUT / "summary_json" / "round7_major_revision_analyses.json"

# 9 họ tấn công thực sự (loại Gaussian Noise và Mem-Reg AQSM control)
ATTACK_ONLY_FAMILIES = [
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
BUDGET_KEYS = ["eps_0.5", "eps_1", "eps_2", "eps_4", "eps_8", "eps_16"]


def r2_np(y: np.ndarray, yhat: np.ndarray) -> float:
    """Tính R^2 chuẩn không thiên lệch theo công thức 1 - SSE/SST."""
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0


def oof_ols_ridge(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 1e-6, n_splits: int = 5
) -> np.ndarray:
    """Dự báo out-of-fold bằng OLS chuẩn hóa + ridge nhỏ dưới GroupKFold theo ảnh."""
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(y, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        Xtr, Xte = X[tr], X[te]
        ytr = y[tr]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Ztr = (Xtr - mu) / sd
        Zte = (Xte - mu) / sd
        ym = float(ytr.mean())
        p = Ztr.shape[1]
        beta = np.linalg.solve(Ztr.T @ Ztr + alpha * np.eye(p), Ztr.T @ (ytr - ym))
        preds[te] = ym + Zte @ beta
    return preds


def oof_hgb(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5
) -> np.ndarray:
    """Dự báo out-of-fold phi tuyến bằng HistGradientBoostingRegressor dưới GroupKFold."""
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(y, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        mdl = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=20,
            random_state=42,
        )
        mdl.fit(X[tr], y[tr])
        preds[te] = mdl.predict(X[te])
    return preds


def clustered_bootstrap_delta_r2(
    y: np.ndarray,
    yhat_base: np.ndarray,
    yhat_full: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Ước lượng 95% CI cho Delta R^2_cv bằng image-clustered bootstrap."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq_g)
    # Gom chỉ số theo từng cụm ảnh để resample nhanh O(n_boot * n_g)
    sse_b_g = np.bincount(inv, weights=(y - yhat_base) ** 2, minlength=n_g)
    sse_f_g = np.bincount(inv, weights=(y - yhat_full) ** 2, minlength=n_g)
    sum_y_g = np.bincount(inv, weights=y, minlength=n_g)
    sum_y2_g = np.bincount(inv, weights=y**2, minlength=n_g)
    cnt_g = np.bincount(inv, minlength=n_g).astype(np.float64)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        n_tot = float(cnt_g[idx].sum())
        sy = float(sum_y_g[idx].sum())
        sy2 = float(sum_y2_g[idx].sum())
        sst = sy2 - (sy * sy) / n_tot
        if sst <= 0.0:
            deltas[b] = 0.0
        else:
            deltas[b] = (float(sse_b_g[idx].sum()) - float(sse_f_g[idx].sum())) / sst

    point = r2_np(y, yhat_full) - r2_np(y, yhat_base)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value quanh 0
    p_val = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "r2_base": round(r2_np(y, yhat_base), 4),
        "r2_full": round(r2_np(y, yhat_full), 4),
        "delta_r2": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(min(1.0, p_val), 4),
    }


def analyze_regression_suite(tag: str) -> Dict[str, object]:
    """Chạy toàn bộ hồi quy hai chiều + covariate AP_clean + covariate epsilon cho một backbone."""
    df_all = pd.read_csv(OUT / "raw_csv" / f"per_image_regression_{tag}_r4.csv")
    res: Dict[str, object] = {}

    for regime_name, sub in [
        ("eps_0.5_fixed", df_all[df_all["eps_255"] == 0.5].copy()),
        ("multi_budget_0.5_4_16", df_all.copy()),
    ]:
        y = sub["ap50_drop"].to_numpy(dtype=np.float64)
        groups = sub["image_id"].to_numpy()
        mem = sub[["enc_mem_drift"]].to_numpy(dtype=np.float64)
        turn = sub[["dcg_turnover"]].to_numpy(dtype=np.float64)
        mem_turn = sub[["enc_mem_drift", "dcg_turnover"]].to_numpy(dtype=np.float64)
        joint = sub[["enc_mem_drift", "dcg_turnover", "dec_conf_drop", "dec_box_drift"]].to_numpy(
            dtype=np.float64
        )
        clean = sub[["clean_ap50"]].to_numpy(dtype=np.float64)

        # 1) Không có AP_clean (hai chiều: Turn|Mem và Mem|Turn)
        p_mem = oof_ols_ridge(mem, y, groups)
        p_turn = oof_ols_ridge(turn, y, groups)
        p_mt = oof_ols_ridge(mem_turn, y, groups)
        p_joint = oof_ols_ridge(joint, y, groups)
        p_hgb_mem = oof_hgb(mem, y, groups)
        p_hgb_turn = oof_hgb(turn, y, groups)
        p_hgb_joint = oof_hgb(joint, y, groups)

        # 2) Bổ sung AP_clean làm covariate kiểm soát độ khó nền của ảnh
        p_cl = oof_ols_ridge(clean, y, groups)
        p_cl_mem = oof_ols_ridge(np.hstack([clean, mem]), y, groups)
        p_cl_turn = oof_ols_ridge(np.hstack([clean, turn]), y, groups)
        p_cl_mt = oof_ols_ridge(np.hstack([clean, mem_turn]), y, groups)
        p_cl_joint = oof_ols_ridge(np.hstack([clean, joint]), y, groups)
        p_hgb_cl = oof_hgb(clean, y, groups)
        p_hgb_cl_mem = oof_hgb(np.hstack([clean, mem]), y, groups)
        p_hgb_cl_joint = oof_hgb(np.hstack([clean, joint]), y, groups)

        # 3) Tỷ lệ sụt giảm tương đối y_rel = ap50_drop / clean_ap50 (trên ảnh clean_ap50 > 0)
        pos_mask = sub["clean_ap50"].to_numpy(dtype=np.float64) > 0.0
        y_rel = (
            sub.loc[pos_mask, "ap50_drop"].to_numpy(dtype=np.float64)
            / sub.loc[pos_mask, "clean_ap50"].to_numpy(dtype=np.float64)
        )
        g_rel = groups[pos_mask]
        p_rel_mem = oof_ols_ridge(mem[pos_mask], y_rel, g_rel)
        p_rel_turn = oof_ols_ridge(turn[pos_mask], y_rel, g_rel)
        p_rel_mt = oof_ols_ridge(mem_turn[pos_mask], y_rel, g_rel)
        p_rel_hgb = oof_hgb(joint[pos_mask], y_rel, g_rel)

        block: Dict[str, object] = {
            "n_obs": int(len(sub)),
            "n_images": int(sub["image_id"].nunique()),
            "corr_mem_turn": round(float(np.corrcoef(mem[:, 0], turn[:, 0])[0, 1]), 4),
            "no_clean_cov": {
                "ols_mem": round(r2_np(y, p_mem), 4),
                "ols_turn": round(r2_np(y, p_turn), 4),
                "ols_mem_plus_turn": round(r2_np(y, p_mt), 4),
                "delta_turn_given_mem": clustered_bootstrap_delta_r2(y, p_mem, p_mt, groups),
                "delta_mem_given_turn": clustered_bootstrap_delta_r2(y, p_turn, p_mt, groups),
                "ols_joint": round(r2_np(y, p_joint), 4),
                "hgb_mem": round(r2_np(y, p_hgb_mem), 4),
                "hgb_turn": round(r2_np(y, p_hgb_turn), 4),
                "hgb_joint": round(r2_np(y, p_hgb_joint), 4),
            },
            "with_clean_ap_cov": {
                "ols_clean_only": round(r2_np(y, p_cl), 4),
                "ols_clean_mem": round(r2_np(y, p_cl_mem), 4),
                "ols_clean_turn": round(r2_np(y, p_cl_turn), 4),
                "ols_clean_mem_turn": round(r2_np(y, p_cl_mt), 4),
                "delta_turn_given_clean_mem": clustered_bootstrap_delta_r2(y, p_cl_mem, p_cl_mt, groups),
                "delta_mem_given_clean_turn": clustered_bootstrap_delta_r2(y, p_cl_turn, p_cl_mt, groups),
                "ols_clean_joint": round(r2_np(y, p_cl_joint), 4),
                "hgb_clean_only": round(r2_np(y, p_hgb_cl), 4),
                "hgb_clean_mem": round(r2_np(y, p_hgb_cl_mem), 4),
                "hgb_clean_joint": round(r2_np(y, p_hgb_cl_joint), 4),
            },
            "relative_drop_target": {
                "n_pos": int(pos_mask.sum()),
                "ols_mem": round(r2_np(y_rel, p_rel_mem), 4),
                "ols_turn": round(r2_np(y_rel, p_rel_turn), 4),
                "ols_mem_turn": round(r2_np(y_rel, p_rel_mt), 4),
                "hgb_joint": round(r2_np(y_rel, p_rel_hgb), 4),
            },
        }

        # Bổ sung biến chỉ báo liều epsilon cho chế độ đa mức ngân sách
        if regime_name == "multi_budget_0.5_4_16":
            eps_dummies = np.column_stack(
                [
                    (sub["eps_255"].to_numpy() == 4.0).astype(np.float64),
                    (sub["eps_255"].to_numpy() == 16.0).astype(np.float64),
                ]
            )
            p_eps = oof_ols_ridge(eps_dummies, y, groups)
            p_eps_mem = oof_ols_ridge(np.hstack([eps_dummies, mem]), y, groups)
            p_eps_turn = oof_ols_ridge(np.hstack([eps_dummies, turn]), y, groups)
            p_eps_mt = oof_ols_ridge(np.hstack([eps_dummies, mem_turn]), y, groups)
            p_eps_cl_joint = oof_hgb(np.hstack([eps_dummies, clean, joint]), y, groups)
            block["with_eps_cov"] = {
                "ols_eps_only": round(r2_np(y, p_eps), 4),
                "ols_eps_mem": round(r2_np(y, p_eps_mem), 4),
                "ols_eps_turn": round(r2_np(y, p_eps_turn), 4),
                "ols_eps_mem_turn": round(r2_np(y, p_eps_mt), 4),
                "delta_turn_given_eps_mem": clustered_bootstrap_delta_r2(y, p_eps_mem, p_eps_mt, groups),
                "delta_mem_given_eps_turn": clustered_bootstrap_delta_r2(y, p_eps_turn, p_eps_mt, groups),
                "hgb_eps_clean_joint": round(r2_np(y, p_eps_cl_joint), 4),
            }

        res[regime_name] = block

    # 4) Chế độ N=4,500 (eps=16/255, 3 họ cốt lõi) — ghép causal_anova + encoder_query_dynamics
    csv_dir = OUT / ("raw_csv" if tag == "r18" else "r50_artifacts/raw_csv")
    dyn = pd.read_csv(csv_dir / "encoder_query_dynamics_raw.csv")
    # Lấy các cột cần thiết và ghép với ap50_drop cho aqsm, vanishing, taskpgd
    frames = []
    for atk in ["aqsm", "vanishing", "taskpgd"]:
        ca = pd.read_csv(csv_dir / f"causal_anova_per_image_{atk}.csv")
        sub_d = dyn[dyn["attack"] == atk].copy()
        merged = ca.merge(sub_d, on="image_id", how="inner")
        merged["ap50_drop"] = merged["arm_A_ap50"] - merged["arm_B_ap50"]
        merged["enc_mem_drift"] = 1.0 - merged["cos_all"]
        merged["turn"] = merged["dcg_rank_weighted_turnover_pct"]
        frames.append(merged[["image_id", "arm_A_ap50", "ap50_drop", "enc_mem_drift", "turn"]])
    df45 = pd.concat(frames, ignore_index=True).dropna(
        subset=["arm_A_ap50", "ap50_drop", "enc_mem_drift", "turn"]
    )
    y45 = df45["ap50_drop"].to_numpy(dtype=np.float64)
    g45 = df45["image_id"].to_numpy()
    m45 = df45[["enc_mem_drift"]].to_numpy(dtype=np.float64)
    t45 = df45[["turn"]].to_numpy(dtype=np.float64)
    mt45 = df45[["enc_mem_drift", "turn"]].to_numpy(dtype=np.float64)
    cl45 = df45[["arm_A_ap50"]].to_numpy(dtype=np.float64)

    pm45 = oof_ols_ridge(m45, y45, g45)
    pt45 = oof_ols_ridge(t45, y45, g45)
    pmt45 = oof_ols_ridge(mt45, y45, g45)
    pcl45 = oof_ols_ridge(cl45, y45, g45)
    pcl_m45 = oof_ols_ridge(np.hstack([cl45, m45]), y45, g45)
    pcl_t45 = oof_ols_ridge(np.hstack([cl45, t45]), y45, g45)
    pcl_mt45 = oof_ols_ridge(np.hstack([cl45, mt45]), y45, g45)
    phgb_cl_mt45 = oof_hgb(np.hstack([cl45, mt45]), y45, g45)

    res["n4500_eps16"] = {
        "n_obs": int(len(df45)),
        "n_images": int(df45["image_id"].nunique()),
        "ols_mem": round(r2_np(y45, pm45), 4),
        "ols_turn": round(r2_np(y45, pt45), 4),
        "ols_mem_turn": round(r2_np(y45, pmt45), 4),
        "ols_clean_only": round(r2_np(y45, pcl45), 4),
        "ols_clean_mem": round(r2_np(y45, pcl_m45), 4),
        "ols_clean_turn": round(r2_np(y45, pcl_t45), 4),
        "ols_clean_mem_turn": round(r2_np(y45, pcl_mt45), 4),
        "hgb_clean_mem_turn": round(r2_np(y45, phgb_cl_mt45), 4),
    }
    return res


def analyze_symmetric_inversions(tag: str) -> Dict[str, object]:
    """Phân tích nghịch đảo đối xứng hai trục (tau_m, tau_t), báo cáo rõ tỷ lệ hòa và paired bootstrap."""
    from round6_inversion_sensitivity import load_active_11_families

    sr = load_active_11_families(f"summary_json_{tag}", f"round4_upgrades_{tag}.json")

    def eval_thresholds(tau_m: float, tau_t: float) -> Dict[str, object]:
        inv = conc = tie = 0
        for ek in BUDGET_KEYS:
            for fa, fb in combinations(ATTACK_ONLY_FAMILIES, 2):
                dm = sr[fa][ek]["mAP@50"] - sr[fb][ek]["mAP@50"]
                dt = sr[fa][ek]["turnover_pp"] - sr[fb][ek]["turnover_pp"]
                if abs(dm) < tau_m or abs(dt) < tau_t:
                    tie += 1
                elif dm * dt > 0:
                    inv += 1
                else:
                    conc += 1
        total = inv + conc + tie
        decisive = inv + conc
        return {
            "inverted": inv,
            "concordant": conc,
            "tie": tie,
            "total": total,
            "inverted_pct_all": round(100.0 * inv / total, 1),
            "tie_pct_all": round(100.0 * tie / total, 1),
            "inverted_pct_decisive": round(100.0 * inv / decisive, 1) if decisive else 0.0,
        }

    # Chi tiết cặp Obj.-Matched Enc. BCE vs TOG-Vanishing và TOG-Vanishing vs DAG Mislabeling
    def inspect_pair(fa: str, fb: str) -> List[Dict[str, object]]:
        rows = []
        for ek in BUDGET_KEYS:
            ma, mb_v = sr[fa][ek]["mAP@50"], sr[fb][ek]["mAP@50"]
            ta, tb = sr[fa][ek]["turnover_pp"], sr[fb][ek]["turnover_pp"]
            dm, dt = ma - mb_v, ta - tb
            status_2_2 = (
                "tie"
                if (abs(dm) < 2.0 or abs(dt) < 2.0)
                else ("inverted" if dm * dt > 0 else "concordant")
            )
            status_0_0 = "inverted" if dm * dt > 0 else ("concordant" if dm * dt < 0 else "tie")
            rows.append(
                {
                    "eps": ek,
                    "delta_map": round(dm, 2),
                    "delta_turn": round(dt, 2),
                    "status_tau_2_2": status_2_2,
                    "status_tau_0_0": status_0_0,
                }
            )
        return rows

    # Paired per-image bootstrap trên N=496 ảnh tại eps={0.5, 4, 16}/255 cho các cặp cốt lõi
    df = pd.read_csv(OUT / "raw_csv" / f"per_image_regression_{tag}_r4.csv")
    rng = np.random.default_rng(42)

    def paired_boot_pair(fa: str, fb: str) -> Dict[str, object]:
        out_p = {}
        for eps_val in [0.5, 4.0, 16.0]:
            sa = df[(df["attack"] == fa) & (df["eps_255"] == eps_val)].sort_values("image_id")
            sb = df[(df["attack"] == fb) & (df["eps_255"] == eps_val)].sort_values("image_id")
            assert np.array_equal(sa["image_id"].to_numpy(), sb["image_id"].to_numpy())
            d_ap = sa["adv_ap50"].to_numpy() - sb["adv_ap50"].to_numpy()
            d_tu = sa["unweighted_turnover"].to_numpy() - sb["unweighted_turnover"].to_numpy()
            n = len(d_ap)
            idx = rng.integers(0, n, size=(1000, n))
            b_ap = d_ap[idx].mean(axis=1)
            b_tu = d_tu[idx].mean(axis=1)
            # Cặp đảo chiều có ý nghĩa thống kê nếu cả hai 95% CI không chứa 0 và cùng dấu
            ap_lo, ap_hi = np.percentile(b_ap, [2.5, 97.5])
            tu_lo, tu_hi = np.percentile(b_tu, [2.5, 97.5])
            sig_inv = bool((ap_lo > 0 and tu_lo > 0) or (ap_hi < 0 and tu_hi < 0))
            sig_conc = bool((ap_lo > 0 and tu_hi < 0) or (ap_hi < 0 and tu_lo > 0))
            out_p[f"eps_{eps_val}"] = {
                "mean_delta_ap_i": round(float(d_ap.mean()), 2),
                "delta_ap_i_ci95": [round(float(ap_lo), 2), round(float(ap_hi), 2)],
                "mean_delta_turn": round(float(d_tu.mean()), 2),
                "delta_turn_ci95": [round(float(tu_lo), 2), round(float(tu_hi), 2)],
                "sig_inverted": sig_inv,
                "sig_concordant": sig_conc,
            }
        return out_p

    # Đếm toàn bộ 36 cặp tấn công x 3 mức eps = 108 cặp có kiểm định paired bootstrap 95% CI
    boot_counts = {"sig_inverted": 0, "sig_concordant": 0, "ambiguous": 0, "total": 0}
    for eps_val in [0.5, 4.0, 16.0]:
        sub_e = {
            f: df[(df["attack"] == f) & (df["eps_255"] == eps_val)].sort_values("image_id")
            for f in ATTACK_ONLY_FAMILIES
        }
        for fa, fb in combinations(ATTACK_ONLY_FAMILIES, 2):
            d_ap = sub_e[fa]["adv_ap50"].to_numpy() - sub_e[fb]["adv_ap50"].to_numpy()
            d_tu = sub_e[fa]["unweighted_turnover"].to_numpy() - sub_e[fb]["unweighted_turnover"].to_numpy()
            n = len(d_ap)
            idx = rng.integers(0, n, size=(1000, n))
            ap_lo, ap_hi = np.percentile(d_ap[idx].mean(axis=1), [2.5, 97.5])
            tu_lo, tu_hi = np.percentile(d_tu[idx].mean(axis=1), [2.5, 97.5])
            boot_counts["total"] += 1
            if (ap_lo > 0 and tu_lo > 0) or (ap_hi < 0 and tu_hi < 0):
                boot_counts["sig_inverted"] += 1
            elif (ap_lo > 0 and tu_hi < 0) or (ap_hi < 0 and tu_lo > 0):
                boot_counts["sig_concordant"] += 1
            else:
                boot_counts["ambiguous"] += 1

    return {
        "symmetric_thresholds_216_pairs": {
            "tau_0_0": eval_thresholds(0.0, 0.0),
            "tau_2_0": eval_thresholds(2.0, 0.0),
            "tau_2_2": eval_thresholds(2.0, 2.0),
            "tau_5_2": eval_thresholds(5.0, 2.0),
        },
        "bce_vs_tog_6_budgets": inspect_pair("enc_tog_vanishing", "tog_vanishing"),
        "tog_vs_dag_6_budgets": inspect_pair("tog_vanishing", "dag_mislabel"),
        "paired_boot_bce_vs_tog": paired_boot_pair("enc_tog_vanishing", "tog_vanishing"),
        "paired_boot_tog_vs_dag": paired_boot_pair("tog_vanishing", "dag_mislabel"),
        "paired_boot_aqsm_vs_taskpgd": paired_boot_pair("aqsm", "taskpgd"),
        "paired_boot_108_attack_pairs_eps_0.5_4_16": boot_counts,
    }


def main() -> None:
    """Chạy toàn bộ kiểm định Round 7 và xuất kết quả JSON chuẩn hóa."""
    summary = {
        "r18": {
            "regression": analyze_regression_suite("r18"),
            "inversions": analyze_symmetric_inversions("r18"),
        },
        "r50": {
            "regression": analyze_regression_suite("r50"),
            "inversions": analyze_symmetric_inversions("r50"),
        },
    }
    SAVE_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {SAVE_PATH}")
    for tag in ("r18", "r50"):
        print(f"\n================ {tag.upper()} ================")
        reg = summary[tag]["regression"]
        for k in ("eps_0.5_fixed", "multi_budget_0.5_4_16"):
            b = reg[k]
            nc = b["no_clean_cov"]
            wc = b["with_clean_ap_cov"]
            print(
                f"  [{k}] no_clean: Mem={nc['ols_mem']} Turn={nc['ols_turn']} M+T={nc['ols_mem_plus_turn']} "
                f"| d(T|M)={nc['delta_turn_given_mem']['delta_r2']} d(M|T)={nc['delta_mem_given_turn']['delta_r2']} "
                f"| HGB_J={nc['hgb_joint']}"
            )
            print(
                f"  [{k}] +AP_clean: Clean={wc['ols_clean_only']} Cl+M={wc['ols_clean_mem']} Cl+T={wc['ols_clean_turn']} "
                f"Cl+M+T={wc['ols_clean_mem_turn']} | d(T|Cl,M)={wc['delta_turn_given_clean_mem']['delta_r2']} "
                f"d(M|Cl,T)={wc['delta_mem_given_clean_turn']['delta_r2']} | HGB_Cl+J={wc['hgb_clean_joint']}"
            )
            if "with_eps_cov" in b:
                we = b["with_eps_cov"]
                print(
                    f"  [{k}] +eps: eps={we['ols_eps_only']} eps+M={we['ols_eps_mem']} eps+T={we['ols_eps_turn']} "
                    f"eps+M+T={we['ols_eps_mem_turn']} | HGB_eps+Cl+J={we['hgb_eps_clean_joint']}"
                )
        n45 = reg["n4500_eps16"]
        print(
            f"  [N=4500 eps=16] Mem={n45['ols_mem']} Turn={n45['ols_turn']} M+T={n45['ols_mem_turn']} "
            f"| Clean={n45['ols_clean_only']} Cl+M={n45['ols_clean_mem']} Cl+T={n45['ols_clean_turn']} "
            f"Cl+M+T={n45['ols_clean_mem_turn']} HGB_Cl+MT={n45['hgb_clean_mem_turn']}"
        )
        inv = summary[tag]["inversions"]
        print("  [Symmetric 216 pairs tau=(2,2)]:", inv["symmetric_thresholds_216_pairs"]["tau_2_2"])
        print("  [Paired Boot 108 pairs eps=0.5,4,16]:", inv["paired_boot_108_attack_pairs_eps_0.5_4_16"])
        print("  [BCE vs TOG 6 budgets]:", inv["bce_vs_tog_6_budgets"])
        print("  [Paired Boot BCE vs TOG]:", inv["paired_boot_bce_vs_tog"])
        print("  [Paired Boot TOG vs DAG]:", inv["paired_boot_tog_vs_dag"])


if __name__ == "__main__":
    main()
