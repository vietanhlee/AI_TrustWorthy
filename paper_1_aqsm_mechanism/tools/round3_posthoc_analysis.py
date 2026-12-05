# -*- coding: utf-8 -*-
"""
Phân tích hậu nghiệm phản hồi phản biện vòng 3 (chạy local trên raw CSV/JSON Vast.ai):
  1. Đếm cặp đảo thứ tự (discordant pairs) theo ngưỡng margin tối thiểu (0, 1 pp, 2 pp)
     và riêng trên vùng chưa bão hòa (cả 2 họ có mAP@50 >= 5%), tách cặp có AQSM vs không có AQSM.
  2. Tương quan Spearman khi loại cụm Gaussian (42 điểm adversarial-only = 7 họ x 6 budgets):
     - Pooled Spearman (42 điểm)
     - Partial Spearman kiểm soát epsilon (42 điểm)
     - Fixed-effects Partial Spearman kiểm soát CẢ family lẫn epsilon (42 điểm)
     - Tương quan trong từng họ (within-family Spearman, 6 điểm/họ).
  3. Trích xuất đầy đủ GT Cov. (IoU >= 0.50) cho Bảng 5 (Clean, Vanishing, AQSM, TaskPGD).
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\Edge_Sec\paper_1_aqsm_mechanism\outputs"
CSVS = {
    "R18VD": rf"{BASE}\raw_csv\matched_budget_sweep_raw.csv",
    "R50VD": rf"{BASE}\r50_artifacts\raw_csv\matched_budget_sweep_raw.csv",
}


def partial_spearman_multi(x: np.ndarray, y: np.ndarray, Z_cov: np.ndarray):
    """Tương quan riêng phần trên hạng (rank-residual Pearson) kiểm soát ma trận hiệp biến Z_cov."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    Z = np.column_stack([np.ones(len(x)), Z_cov])
    res_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r, _ = stats.pearsonr(res_x, res_y)
    df = len(x) - Z.shape[1] - 1
    t_val = r * np.sqrt(max(df, 1) / max(1e-12, 1.0 - r ** 2))
    p_val = 2.0 * stats.t.sf(abs(t_val), max(df, 1))
    return float(r), float(p_val)


def main():
    out = {}
    for model, path in CSVS.items():
        df_all = pd.read_csv(path)
        df48 = df_all[df_all["attack"] != "box_misalign"].reset_index(drop=True)
        df42 = df48[df48["attack"] != "gaussian_noise"].reset_index(drop=True)

        # 1. Margin-filtered discordant pairs trên 48 điểm (turnover vs mAP@50)
        margins_summary = {}
        for m_pp in (0.0, 1.0, 2.0):
            tot_pairs = 0
            disc_all, disc_aqsm, disc_no_aqsm = 0, 0, 0
            unsat_tot, unsat_disc, unsat_aqsm, unsat_no_aqsm = 0, 0, 0, 0
            for eps, g in df48.groupby("epsilon_label", sort=False):
                g = g.set_index("attack")
                for a, b in itertools.combinations(g.index, 2):
                    tot_pairs += 1
                    dm = float(g.loc[a, "mAP50"] - g.loc[b, "mAP50"])
                    dt = float(g.loc[a, "mean_evicted_ratio"] - g.loc[b, "mean_evicted_ratio"]) * 100.0
                    is_inv = (dm * dt > 0) and (abs(dm) >= m_pp) and (abs(dt) >= m_pp)
                    has_aqsm = ("aqsm" in (a, b))
                    if is_inv:
                        disc_all += 1
                        if has_aqsm:
                            disc_aqsm += 1
                        else:
                            disc_no_aqsm += 1
                    # Vùng không đáy: ít nhất 1 hoặc cả 2 họ >= 5% mAP@50
                    if g.loc[a, "mAP50"] >= 5.0 and g.loc[b, "mAP50"] >= 5.0:
                        unsat_tot += 1
                        if is_inv:
                            unsat_disc += 1
                            if has_aqsm:
                                unsat_aqsm += 1
                            else:
                                unsat_no_aqsm += 1
            margins_summary[f"margin_{m_pp:g}pp"] = {
                "all_168_pairs": {
                    "discordant": disc_all,
                    "aqsm_pairs_of_42": disc_aqsm,
                    "non_aqsm_pairs_of_126": disc_no_aqsm,
                },
                "both_map_ge_5pct": {
                    "eligible_pairs": unsat_tot,
                    "discordant": unsat_disc,
                    "aqsm_involved": unsat_aqsm,
                    "non_aqsm": unsat_no_aqsm,
                },
            }

        # 2. Tương quan 42 điểm adversarial-only (loại Gaussian) & kiểm soát family + epsilon
        fam_dummies = pd.get_dummies(df42["attack"], drop_first=True, dtype=float).values
        eps_rank = stats.rankdata(df42["epsilon_val"].values)[:, None]
        Z_fam_eps = np.column_stack([eps_rank, fam_dummies])

        corr42 = {}
        for label, col in [("turnover", "mean_evicted_ratio"), ("post_enc_cos", "post_encoder_cosine")]:
            r_pool, p_pool = stats.spearmanr(df42[col], df42["mAP50"])
            r_eps, p_eps = partial_spearman_multi(df42[col].values, df42["mAP50"].values, eps_rank)
            r_fe, p_fe = partial_spearman_multi(df42[col].values, df42["mAP50"].values, Z_fam_eps)
            wf = {}
            for atk, g in df42.groupby("attack", sort=False):
                rw, _ = stats.spearmanr(g[col], g["mAP50"])
                wf[atk] = round(float(rw), 3)
            corr42[label] = {
                "pooled_42": {"rho": round(float(r_pool), 3), "p": float(f"{p_pool:.2e}")},
                "partial_eps_42": {"rho": round(r_eps, 3), "p": float(f"{p_eps:.2e}")},
                "partial_family_and_eps_42": {"rho": round(r_fe, 3), "p": float(f"{p_fe:.2e}")},
                "within_family_min_max": [min(wf.values()), max(wf.values())],
                "within_family_all": wf,
            }

        out[model] = {"margin_inversions": margins_summary, "adversarial_only_42_corr": corr42}

    # 3. Trích xuất GT Cov (IoU >= 0.50) cho Bảng 5 từ query_selection_dynamics.json
    iou50 = {}
    for model, sub in [("R18VD", "summary_json_r18"), ("R50VD", "summary_json_r50")]:
        d = json.load(open(rf"{BASE}\{sub}\query_selection_dynamics.json"))
        iou50[model] = {k: v for k, v in d.items() if isinstance(v, dict) and any("iou" in str(kk).lower() or "cov" in str(kk).lower() for kk in v.keys())}
        if not iou50[model]:
            iou50[model] = d
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== GT COV IoU>=0.50 KEYS ===")
    for model, sub in [("R18VD", "summary_json_r18"), ("R50VD", "summary_json_r50")]:
        for fn in ["query_selection_dynamics.json", "encoder_query_dynamics.json"]:
            d = json.load(open(rf"{BASE}\{sub}\{fn}"))
            s = json.dumps(d)
            if "0.50" in s or "iou50" in s.lower() or "iou_50" in s.lower() or "26.9" in s or "45.55" in s:
                print(model, fn, "MATCHED:")
                for k, v in d.items():
                    if isinstance(v, dict):
                        sub_vals = {kk: vv for kk, vv in v.items() if "iou" in kk.lower() or "cov" in kk.lower()}
                        if sub_vals:
                            print(" ", k, sub_vals)


if __name__ == "__main__":
    main()
