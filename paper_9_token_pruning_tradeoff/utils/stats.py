# -*- coding: utf-8 -*-
"""
Module: paper_9_token_pruning_tradeoff.utils.stats
Mục đích: Thư viện thống kê suy luận phi tham số & tham số 12 mô-đun chuẩn tạp chí Q1:
  1. Percentile-Bootstrap 95% CI (B=10,000 vector hóa).
  2. Wilson Score 95% CI cho tỷ lệ nhị thức.
  3. Paired Wilcoxon Signed-Rank + Matched-Pairs Rank-Biserial r_rb + Cliff's delta.
  4. Multiple-Testing Corrections: Holm-Bonferroni (FWER) & Benjamini-Hochberg (FDR).
  5. Exact McNemar Test cho tỷ lệ nhị phân ghép cặp.
  6. Two-Tier Multi-Seed Inference (Across-seed SD/CV% + Within-seed Wilcoxon/Worst-Case + ICC(2,1)).
  7. 2x2 Repeated-Measures Factorial ANOVA (Main Effects, Interaction, Partial eta_p^2, Super-Additive CI).
  8. 2x2x2 3-Way Repeated-Measures ANOVA (tổng quát hóa cho thiết kế 3 nhân tố).
  9. Image-Grouped Cross-Validated Regression (OLS + HistGradientBoosting), Incremental delta R^2_cv & VIF.
 10. Cross-Objective Pairwise Ranking Inversion Matrix (margin >= 2 pp, Spearman rho, Kendall tau).
 11. Paired Two One-Sided Tests (Paired TOST) kiểm định tương đương độ trễ (Timing Invariance).
 12. Calibration & Detection Diagnostics (ECE, Brier Score, ROC-AUC Bootstrap CI, TPR@5%FPR).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold


def _finite_1d(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


# -----------------------------------------------------------------------------
# 1. PERCENTILE-BOOTSTRAP 95% CI
# -----------------------------------------------------------------------------
def bootstrap_ci_95(
    data: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Tính khoảng tin cậy 95% bằng Percentile-Bootstrap Resampling vector hóa."""
    arr = _finite_1d(data)
    n = int(arr.size)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 512):
        stop = min(start + 512, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        boot_means[start:stop] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


# -----------------------------------------------------------------------------
# 2. WILSON SCORE 95% CI
# -----------------------------------------------------------------------------
def wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Tính khoảng tin cậy Wilson Score cho tỷ lệ nhị thức p = successes / total."""
    if total <= 0:
        return (0.0, 0.0)
    p_hat = float(successes) / float(total)
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt(max(0.0, (p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total))) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


# -----------------------------------------------------------------------------
# 3. PAIRED WILCOXON, RANK-BISERIAL r_rb & CLIFF'S DELTA
# -----------------------------------------------------------------------------
def compute_rank_biserial_paired(diff: np.ndarray) -> float:
    """Tính Matched-Pairs Rank-Biserial Correlation r_rb = (W+ - W-) / (W+ + W-)."""
    arr = np.asarray(diff, dtype=np.float64).ravel()
    nz = arr[np.isfinite(arr) & (arr != 0.0)]
    if nz.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    denom = float(np.sum(ranks))
    if denom <= 0.0:
        return 0.0
    w_pos = float(np.sum(ranks[nz > 0.0]))
    w_neg = float(np.sum(ranks[nz < 0.0]))
    return float((w_pos - w_neg) / denom)


def compute_cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Tính Cliff's delta phi tham số giữa hai phân phối a và b."""
    xa = _finite_1d(a)
    xb = _finite_1d(b)
    if xa.size == 0 or xb.size == 0:
        return 0.0
    diff_mat = xa[:, None] - xb[None, :]
    gt = float(np.sum(diff_mat > 0.0))
    lt = float(np.sum(diff_mat < 0.0))
    return float((gt - lt) / (xa.size * xb.size))


def paired_diff_test(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Kiểm định khác biệt ghép cặp (a - b) kèm Bootstrap CI, Wilcoxon p, r_rb và Cliff's delta."""
    arr_a = np.asarray(a, dtype=np.float64).ravel()
    arr_b = np.asarray(b, dtype=np.float64).ravel()
    if arr_a.size != arr_b.size:
        raise ValueError(f"Kích thước mẫu ghép cặp không khớp: {arr_a.size} vs {arr_b.size}")
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    xa, xb = arr_a[mask], arr_b[mask]
    diff = xa - xb
    n = int(diff.size)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "median_diff": 0.0,
            "iqr_diff": [0.0, 0.0],
            "ci_95": [0.0, 0.0],
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
            "cliffs_delta": 0.0,
            "is_significant_05": False,
        }
    if np.all(diff == 0.0):
        p_val = 1.0
    else:
        try:
            _, p_raw = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            p_val = float(p_raw) if np.isfinite(p_raw) else 1.0
        except ValueError:
            p_val = 1.0
    q25, q75 = np.percentile(diff, [25.0, 75.0])
    ci_lo, ci_hi = bootstrap_ci_95(diff, n_boot=n_boot, seed=seed)
    return {
        "n": n,
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "median_diff": float(np.median(diff)),
        "iqr_diff": [float(q25), float(q75)],
        "ci_95": [ci_lo, ci_hi],
        "p_value": p_val,
        "rank_biserial_r": compute_rank_biserial_paired(diff),
        "cliffs_delta": compute_cliffs_delta(xa, xb),
        "is_significant_05": bool(p_val < 0.05),
    }


# -----------------------------------------------------------------------------
# 4. MULTIPLE-TESTING CORRECTIONS: HOLM-BONFERRONI & BENJAMINI-HOCHBERG FDR
# -----------------------------------------------------------------------------
def holm_bonferroni_adjust(
    p_values: Union[Dict[str, Optional[float]], Sequence[Optional[float]]],
) -> Union[Dict[str, Optional[float]], List[Optional[float]]]:
    """Hiệu chỉnh đa kiểm định Holm-Bonferroni step-down (FWER control)."""
    is_dict = isinstance(p_values, dict)
    items = list(p_values.items()) if is_dict else list(enumerate(p_values))
    valid = [(k, float(v)) for k, v in items if v is not None and np.isfinite(float(v))]
    m = len(valid)
    adjusted: Dict[Any, Optional[float]] = {k: None for k, _ in items}
    if m > 0:
        ordered = sorted(valid, key=lambda kv: kv[1])
        running_max = 0.0
        for idx, (k, p_raw) in enumerate(ordered):
            cand = min(1.0, p_raw * float(m - idx))
            running_max = max(running_max, cand)
            adjusted[k] = float(running_max)
    if is_dict:
        return adjusted
    return [adjusted[i] for i in range(len(items))]


def benjamini_hochberg_adjust(
    p_values: Union[Dict[str, Optional[float]], Sequence[Optional[float]]],
) -> Union[Dict[str, Optional[float]], List[Optional[float]]]:
    """Hiệu chỉnh đa kiểm định Benjamini-Hochberg step-up (FDR control)."""
    is_dict = isinstance(p_values, dict)
    items = list(p_values.items()) if is_dict else list(enumerate(p_values))
    valid = [(k, float(v)) for k, v in items if v is not None and np.isfinite(float(v))]
    m = len(valid)
    adjusted: Dict[Any, Optional[float]] = {k: None for k, _ in items}
    if m > 0:
        ordered = sorted(valid, key=lambda kv: kv[1])
        running_min = 1.0
        for rev_idx in range(m - 1, -1, -1):
            k, p_raw = ordered[rev_idx]
            rank = rev_idx + 1
            cand = min(1.0, p_raw * float(m) / float(rank))
            running_min = min(running_min, cand)
            adjusted[k] = float(running_min)
    if is_dict:
        return adjusted
    return [adjusted[i] for i in range(len(items))]


# -----------------------------------------------------------------------------
# 5. EXACT MCNEMAR TEST CHO TỶ LỆ NHỊ PHÂN GHÉP CẶP
# -----------------------------------------------------------------------------
def exact_mcnemar_test(
    outcomes_a: Sequence[int],
    outcomes_b: Sequence[int],
) -> Dict[str, Any]:
    """Kiểm định McNemar chính xác (binomial exact) cho hai chuỗi nhị phân ghép cặp."""
    a = np.asarray(outcomes_a, dtype=np.int64).ravel() > 0
    b = np.asarray(outcomes_b, dtype=np.int64).ravel() > 0
    if a.size != b.size:
        raise ValueError("Hai chuỗi nhị phân McNemar phải cùng độ dài.")
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n00 = int(np.sum((~a) & (~b)))
    discordant = n10 + n01
    if discordant == 0:
        p_val = 1.0
    else:
        res = stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
    return {
        "n": int(a.size),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "discordant": discordant,
        "rate_a": float(np.mean(a)) if a.size else 0.0,
        "rate_b": float(np.mean(b)) if b.size else 0.0,
        "p_value": p_val,
        "is_significant_05": bool(p_val < 0.05),
    }


# -----------------------------------------------------------------------------
# 6. TWO-TIER MULTI-SEED INFERENCE + ICC(2, 1)
# -----------------------------------------------------------------------------
def compute_icc_2_1(matrix_n_by_k: np.ndarray) -> float:
    """Tính Intraclass Correlation Coefficient ICC(2,1) đánh giá tính nhất quán đa seed."""
    mat = np.asarray(matrix_n_by_k, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("Ma trận đầu vào ICC phải có dạng [N_images, K_seeds].")
    n, k = mat.shape
    if n < 2 or k < 2:
        return 1.0
    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((mat - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)
    ms_r = ss_rows / max(1, n - 1)
    ms_c = ss_cols / max(1, k - 1)
    ms_e = ss_err / max(1, (n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e)) / float(n)
    if abs(denom) < 1e-12:
        return 1.0
    return float(np.clip((ms_r - ms_e) / denom, -1.0, 1.0))


def two_tier_multiseed_inference(
    seed_to_per_image: Dict[int, Sequence[float]],
    baseline_per_image: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Kiểm định 2 tầng chuẩn bài báo:
      - Tier 1: Độ ổn định giữa các hạt giống (mean, SD ddof=1, CV%, min, max).
      - Tier 2a: Kiểm định Wilcoxon ghép cặp cho TỪNG seed + Worst-case seed.
      - Tier 2b: Độ nhất quán theo từng ảnh giữa các seed (ICC(2,1) & mean Spearman rho).
      - Tier 2c: Cluster-pooled per-image mean đối chiếu baseline.
    """
    ordered_seeds = sorted(seed_to_per_image.keys())
    arrays = [np.asarray(seed_to_per_image[s], dtype=np.float64).ravel() for s in ordered_seeds]
    base = np.asarray(baseline_per_image, dtype=np.float64).ravel()
    seed_means = [float(np.mean(a)) for a in arrays]
    mean_across = float(np.mean(seed_means)) if seed_means else 0.0
    sd_across = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
    cv_pct = float(100.0 * sd_across / (abs(mean_across) + 1e-12))

    within_seed: Dict[str, Any] = {}
    worst_p = 0.0
    for s, arr in zip(ordered_seeds, arrays):
        res = paired_diff_test(arr, base, n_boot=min(2000, n_boot), seed=seed + int(s))
        within_seed[str(s)] = res
        worst_p = max(worst_p, float(res["p_value"]))

    mat = np.stack(arrays, axis=1) if arrays else np.zeros((0, 0), dtype=np.float64)
    icc = compute_icc_2_1(mat) if mat.size else 1.0
    pair_rhos: List[float] = []
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            if np.std(arrays[i]) < 1e-12 or np.std(arrays[j]) < 1e-12:
                pair_rhos.append(1.0 if np.allclose(arrays[i], arrays[j]) else 0.0)
            else:
                r_val, _ = stats.spearmanr(arrays[i], arrays[j])
                if np.isfinite(r_val):
                    pair_rhos.append(float(r_val))

    pooled = np.mean(mat, axis=1) if mat.size else np.zeros((0,), dtype=np.float64)
    pooled_test = paired_diff_test(pooled, base, n_boot=n_boot, seed=seed)
    return {
        "tier1_seed_stability": {
            "seeds": ordered_seeds,
            "seed_means": seed_means,
            "mean": mean_across,
            "sd": sd_across,
            "min": float(np.min(seed_means)) if seed_means else 0.0,
            "max": float(np.max(seed_means)) if seed_means else 0.0,
            "cv_pct": cv_pct,
        },
        "tier2a_within_seed_paired": within_seed,
        "tier2a_worst_case_p": float(worst_p),
        "tier2b_inter_seed_consistency": {
            "icc_2_1": icc,
            "mean_pairwise_spearman": float(np.mean(pair_rhos)) if pair_rhos else 1.0,
        },
        "tier2c_cluster_pooled_vs_baseline": pooled_test,
    }


# -----------------------------------------------------------------------------
# 7. 2x2 REPEATED-MEASURES FACTORIAL ANOVA (A x B)
# -----------------------------------------------------------------------------
def repeated_measures_anova_2x2(
    y00: Sequence[float],
    y10: Sequence[float],
    y01: Sequence[float],
    y11: Sequence[float],
    factor_a_name: str = "FactorA",
    factor_b_name: str = "FactorB",
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Phân tích phương sai lặp lại 2x2 trên cùng tập ảnh (y00=clean, y10=A_only, y01=B_only, y11=both).
    Báo cáo F-stat, p-value, partial eta_p^2, marginal effects và super-additive interaction CI.
    """
    a00 = np.asarray(y00, dtype=np.float64).ravel()
    a10 = np.asarray(y10, dtype=np.float64).ravel()
    a01 = np.asarray(y01, dtype=np.float64).ravel()
    a11 = np.asarray(y11, dtype=np.float64).ravel()
    n = int(a00.size)
    if not (n == a10.size == a01.size == a11.size) or n < 2:
        raise ValueError("Cần ít nhất 2 mẫu ghép cặp đầy đủ cho 2x2 RM-ANOVA.")

    # Các tổ hợp trực giao cho thiết kế 2x2 trong chủ thể (within-subject)
    c_a = 0.5 * ((a10 + a11) - (a00 + a01))
    c_b = 0.5 * ((a01 + a11) - (a00 + a10))
    c_ab = (a11 - a10) - (a01 - a00)

    def _contrast_stats(c: np.ndarray) -> Dict[str, Any]:
        mean_c = float(np.mean(c))
        ss_eff = float(n) * (mean_c ** 2)
        ss_err = float(np.sum((c - mean_c) ** 2))
        df1, df2 = 1, n - 1
        if ss_err <= 1e-15:
            f_val = float("inf") if ss_eff > 1e-15 else 0.0
            p_val = 0.0 if ss_eff > 1e-15 else 1.0
            eta_p2 = 1.0 if ss_eff > 1e-15 else 0.0
        else:
            f_val = (ss_eff / df1) / (ss_err / df2)
            p_val = float(stats.f.sf(f_val, df1, df2))
            eta_p2 = float(ss_eff / (ss_eff + ss_err))
        ci_lo, ci_hi = bootstrap_ci_95(c, n_boot=n_boot, seed=seed)
        return {
            "mean_effect": mean_c,
            "ci_95": [ci_lo, ci_hi],
            "f_stat": None if not np.isfinite(f_val) else float(f_val),
            "df": [df1, df2],
            "p_value": p_val,
            "partial_eta_sq": eta_p2,
        }

    return {
        "n": n,
        "cell_means": {
            "00": float(np.mean(a00)),
            "10": float(np.mean(a10)),
            "01": float(np.mean(a01)),
            "11": float(np.mean(a11)),
        },
        f"main_{factor_a_name}": _contrast_stats(c_a),
        f"main_{factor_b_name}": _contrast_stats(c_b),
        f"interaction_{factor_a_name}_x_{factor_b_name}": _contrast_stats(c_ab),
    }


# -----------------------------------------------------------------------------
# 8. 2x2x2 3-WAY REPEATED-MEASURES ANOVA (A x B x C)
# -----------------------------------------------------------------------------
def repeated_measures_anova_2x2x2(
    cells: Dict[str, Sequence[float]],
    factor_names: Tuple[str, str, str] = ("M_V", "M_T", "Q"),
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Phân tích phương sai lặp lại 3 chiều 2x2x2 trên khóa nhị phân '000'..'111'.
    Tách đầy đủ 3 Main Effects, 3 Two-Way Interactions, và 1 Three-Way Interaction.
    """
    required_keys = ("000", "100", "010", "001", "110", "101", "011", "111")
    arrs = {k: np.asarray(cells[k], dtype=np.float64).ravel() for k in required_keys}
    n = int(arrs["000"].size)
    if any(v.size != n for v in arrs.values()) or n < 2:
        raise ValueError("Cần đủ 8 nhánh '000'..'111' cùng kích thước >= 2 cho 2x2x2 RM-ANOVA.")

    fa, fb, fc = factor_names
    # Bảng dấu trực giao chuẩn cho thiết kế giai thừa 2^3
    contrasts = {
        f"main_{fa}": 0.25 * ((arrs["100"] + arrs["110"] + arrs["101"] + arrs["111"]) - (arrs["000"] + arrs["010"] + arrs["001"] + arrs["011"])),
        f"main_{fb}": 0.25 * ((arrs["010"] + arrs["110"] + arrs["011"] + arrs["111"]) - (arrs["000"] + arrs["100"] + arrs["001"] + arrs["101"])),
        f"main_{fc}": 0.25 * ((arrs["001"] + arrs["101"] + arrs["011"] + arrs["111"]) - (arrs["000"] + arrs["100"] + arrs["010"] + arrs["110"])),
        f"inter_{fa}_x_{fb}": 0.5 * (((arrs["110"] + arrs["111"]) - (arrs["100"] + arrs["101"])) - ((arrs["010"] + arrs["011"]) - (arrs["000"] + arrs["001"]))),
        f"inter_{fa}_x_{fc}": 0.5 * (((arrs["101"] + arrs["111"]) - (arrs["100"] + arrs["110"])) - ((arrs["001"] + arrs["011"]) - (arrs["000"] + arrs["010"]))),
        f"inter_{fb}_x_{fc}": 0.5 * (((arrs["011"] + arrs["111"]) - (arrs["010"] + arrs["110"])) - ((arrs["001"] + arrs["101"]) - (arrs["000"] + arrs["100"]))),
        f"inter_{fa}_x_{fb}_x_{fc}": ((arrs["111"] - arrs["110"]) - (arrs["101"] - arrs["100"])) - ((arrs["011"] - arrs["010"]) - (arrs["001"] - arrs["000"])),
    }

    effects: Dict[str, Any] = {}
    raw_ps: Dict[str, float] = {}
    for name, c in contrasts.items():
        mean_c = float(np.mean(c))
        ss_eff = float(n) * (mean_c ** 2)
        ss_err = float(np.sum((c - mean_c) ** 2))
        if ss_err <= 1e-15:
            f_val = float("inf") if ss_eff > 1e-15 else 0.0
            p_val = 0.0 if ss_eff > 1e-15 else 1.0
            eta_p2 = 1.0 if ss_eff > 1e-15 else 0.0
        else:
            f_val = (ss_eff / 1.0) / (ss_err / float(n - 1))
            p_val = float(stats.f.sf(f_val, 1, n - 1))
            eta_p2 = float(ss_eff / (ss_eff + ss_err))
        ci_lo, ci_hi = bootstrap_ci_95(c, n_boot=n_boot, seed=seed)
        effects[name] = {
            "mean_effect": mean_c,
            "ci_95": [ci_lo, ci_hi],
            "f_stat": None if not np.isfinite(f_val) else float(f_val),
            "df": [1, n - 1],
            "p_value": p_val,
            "partial_eta_sq": eta_p2,
        }
        raw_ps[name] = p_val

    holm_ps = holm_bonferroni_adjust(raw_ps)
    for name in effects:
        effects[name]["p_holm"] = holm_ps[name]

    return {
        "n": n,
        "cell_means": {k: float(np.mean(v)) for k, v in arrs.items()},
        "effects": effects,
    }


# -----------------------------------------------------------------------------
# 9. IMAGE-GROUPED INCREMENTAL R^2_cv, GBDT R^2_cv & VIF
# -----------------------------------------------------------------------------
def compute_vif(x_base: Sequence[float], x_added: Sequence[float]) -> float:
    """Tính Variance Inflation Factor (VIF = 1 / (1 - r^2)) giữa hai biến giải thích."""
    a = np.asarray(x_base, dtype=np.float64).ravel()
    b = np.asarray(x_added, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 3 or np.std(a[mask]) < 1e-12 or np.std(b[mask]) < 1e-12:
        return 1.0
    r = float(np.corrcoef(a[mask], b[mask])[0, 1])
    r2 = min(0.9999, r * r)
    return float(1.0 / (1.0 - r2))


def image_grouped_incremental_r2(
    image_ids: Sequence[Any],
    y_target: Sequence[float],
    x_memory_drift: Sequence[float],
    x_routing_metric: Sequence[float],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Hồi quy chéo phân nhóm theo image_id (tránh rò rỉ cùng một ảnh giữa train và test):
      - Đo R^2_cv tuyến tính (Ridge nhỏ) của memory_drift thuần vs. (memory_drift + routing_metric).
      - Đo Incremental Delta R^2_cv và R^2_cv phi tuyến (HistGradientBoostingRegressor).
      - Đo Pearson r và VIF giữa hai đặc trưng telemetry.
    """
    groups = np.asarray(image_ids)
    y = np.asarray(y_target, dtype=np.float64).ravel()
    xm = np.asarray(x_memory_drift, dtype=np.float64).ravel()
    xr = np.asarray(x_routing_metric, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(xm) & np.isfinite(xr)
    groups, y, xm, xr = groups[mask], y[mask], xm[mask], xr[mask]

    uniq_groups = np.unique(groups)
    k_folds = min(int(n_splits), int(uniq_groups.size))
    if k_folds < 2 or y.size < 4 or np.std(y) < 1e-12:
        return {
            "n_samples": int(y.size),
            "n_unique_images": int(uniq_groups.size),
            "pearson_r_predictors": 0.0,
            "vif": 1.0,
            "r2_cv_memory_linear": 0.0,
            "r2_cv_joint_linear": 0.0,
            "delta_r2_cv_linear": 0.0,
            "r2_cv_joint_gbdt": 0.0,
            "unexplained_variance_gbdt_pct": 100.0,
        }

    gkf = GroupKFold(n_splits=k_folds)
    x1 = xm[:, None]
    x2 = np.column_stack([xm, xr])
    pred_m = np.zeros_like(y)
    pred_j = np.zeros_like(y)
    pred_g = np.zeros_like(y)

    for tr_idx, te_idx in gkf.split(x2, y, groups):
        m_lin = Ridge(alpha=1e-4)
        m_lin.fit(x1[tr_idx], y[tr_idx])
        pred_m[te_idx] = m_lin.predict(x1[te_idx])

        j_lin = Ridge(alpha=1e-4)
        j_lin.fit(x2[tr_idx], y[tr_idx])
        pred_j[te_idx] = j_lin.predict(x2[te_idx])

        gbdt = HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=40,
            min_samples_leaf=max(2, min(10, tr_idx.size // 4)),
            random_state=seed,
        )
        gbdt.fit(x2[tr_idx], y[tr_idx])
        pred_g[te_idx] = gbdt.predict(x2[te_idx])

    r2_m = float(r2_score(y, pred_m))
    r2_j = float(r2_score(y, pred_j))
    r2_g = float(r2_score(y, pred_g))
    r_pred = float(np.corrcoef(xm, xr)[0, 1]) if (np.std(xm) > 1e-12 and np.std(xr) > 1e-12) else 0.0
    return {
        "n_samples": int(y.size),
        "n_unique_images": int(uniq_groups.size),
        "pearson_r_predictors": r_pred,
        "vif": compute_vif(xm, xr),
        "r2_cv_memory_linear": r2_m,
        "r2_cv_joint_linear": r2_j,
        "delta_r2_cv_linear": float(r2_j - r2_m),
        "r2_cv_joint_gbdt": r2_g,
        "unexplained_variance_gbdt_pct": float(max(0.0, 100.0 * (1.0 - max(0.0, r2_g)))),
    }


# -----------------------------------------------------------------------------
# 10. CROSS-OBJECTIVE PAIRWISE RANKING INVERSION MATRIX
# -----------------------------------------------------------------------------
def cross_objective_ranking_inversion(
    attack_records: Sequence[Dict[str, Any]],
    telemetry_key: str,
    severity_key: str,
    margin_threshold: float = 2.0,
    higher_telemetry_means_worse: bool = True,
) -> Dict[str, Any]:
    """
    Đo tỷ lệ cặp tấn công bị đảo ngược thứ tự (inversion) giữa telemetry và mức độ nghiêm trọng
    tại ngưỡng cách biệt >= margin_threshold trong cùng một ngân sách nhiễu.
    """
    n = len(attack_records)
    if n < 2:
        return {
            "n_attacks": n,
            "total_pairs": 0,
            "margin_eligible_pairs": 0,
            "inverted_pairs": 0,
            "inversion_rate_pct": 0.0,
            "spearman_rho": 0.0,
            "kendall_tau": 0.0,
            "inversions_detail": [],
        }
    t_vals = np.array([float(r[telemetry_key]) for r in attack_records], dtype=np.float64)
    s_vals = np.array([float(r[severity_key]) for r in attack_records], dtype=np.float64)
    sign = 1.0 if higher_telemetry_means_worse else -1.0

    total_pairs = 0
    eligible = 0
    inverted = 0
    details: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            sev_diff = s_vals[i] - s_vals[j]
            if abs(sev_diff) >= margin_threshold:
                eligible += 1
                tel_diff = sign * (t_vals[i] - t_vals[j])
                if tel_diff * sev_diff < 0.0:
                    inverted += 1
                    details.append({
                        "attack_a": str(attack_records[i].get("attack", i)),
                        "attack_b": str(attack_records[j].get("attack", j)),
                        "severity_diff": float(sev_diff),
                        "telemetry_diff": float(t_vals[i] - t_vals[j]),
                    })

    if np.std(t_vals) < 1e-12 or np.std(s_vals) < 1e-12:
        rho, tau = 0.0, 0.0
    else:
        rho, _ = stats.spearmanr(sign * t_vals, s_vals)
        tau, _ = stats.kendalltau(sign * t_vals, s_vals)
    return {
        "n_attacks": n,
        "total_pairs": total_pairs,
        "margin_eligible_pairs": eligible,
        "inverted_pairs": inverted,
        "inversion_rate_pct": float(100.0 * inverted / eligible) if eligible > 0 else 0.0,
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "kendall_tau": float(tau) if np.isfinite(tau) else 0.0,
        "inversions_detail": details,
    }


# -----------------------------------------------------------------------------
# 11. PAIRED TOST EQUIVALENCE TEST (TIMING INVARIANCE)
# -----------------------------------------------------------------------------
def paired_tost_equivalence(
    latencies_a_ms: Sequence[float],
    latencies_b_ms: Sequence[float],
    delta_ms: float = 1.0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Kiểm định tương đương Paired Two One-Sided Tests (TOST) trong biên +-delta_ms."""
    a = np.asarray(latencies_a_ms, dtype=np.float64).ravel()
    b = np.asarray(latencies_b_ms, dtype=np.float64).ravel()
    if a.size != b.size or a.size < 2:
        raise ValueError("Cần ít nhất 2 cặp đo độ trễ khớp độ dài cho Paired TOST.")
    diff = a - b
    n = int(diff.size)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    if se_d <= 1e-12:
        eq = abs(mean_d) < delta_ms
        p_tost = 0.0 if eq else 1.0
        t_low = float("inf") if mean_d > -delta_ms else float("-inf")
        t_high = float("-inf") if mean_d < delta_ms else float("inf")
    else:
        t_low = (mean_d - (-delta_ms)) / se_d
        t_high = (mean_d - delta_ms) / se_d
        p_low = float(stats.t.sf(t_low, df))
        p_high = float(stats.t.cdf(t_high, df))
        p_tost = max(p_low, p_high)
        eq = p_tost < alpha
    return {
        "n": n,
        "mean_a_ms": float(np.mean(a)),
        "mean_b_ms": float(np.mean(b)),
        "mean_diff_ms": mean_d,
        "std_diff_ms": sd_d,
        "delta_ms": float(delta_ms),
        "p_tost": float(p_tost),
        "is_equivalent": bool(eq),
        "p95_a_ms": float(np.percentile(a, 95)),
        "p95_b_ms": float(np.percentile(b, 95)),
    }


# -----------------------------------------------------------------------------
# 12. CALIBRATION (ECE/BRIER) & WATCHDOG ROC / TPR@5%FPR
# -----------------------------------------------------------------------------
def compute_ece_and_brier(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, float]:
    """Tính Expected Calibration Error (ECE) và Brier Score cho xác suất dự đoán."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0 or p.size != y.size:
        return {"ece": 0.0, "brier": 0.0}
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (p >= lo) & (p <= hi if idx == n_bins - 1 else p < hi)
        if np.any(in_bin):
            weight = float(np.mean(in_bin))
            ece += weight * abs(float(np.mean(p[in_bin])) - float(np.mean(y[in_bin])))
    return {"ece": float(ece), "brier": brier}


def compute_detector_roc_metrics(
    clean_scores: Sequence[float],
    adv_scores: Sequence[float],
    target_fpr: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Đánh giá bộ giám sát an ninh (AUROC + Bootstrap CI + TPR tại ngưỡng target_fpr)."""
    c = _finite_1d(clean_scores)
    a = _finite_1d(adv_scores)
    if c.size == 0 or a.size == 0:
        return {"auroc": 0.5, "auroc_ci_95": [0.5, 0.5], "tpr_at_target_fpr": 0.0, "threshold": 0.0}
    y_true = np.concatenate([np.zeros(c.size, dtype=np.int64), np.ones(a.size, dtype=np.int64)])
    y_score = np.concatenate([c, a])
    auc_val = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if valid_idx.size > 0:
        best_i = int(valid_idx[-1])
        tpr_at = float(tpr[best_i])
        thresh = float(thresholds[best_i])
    else:
        tpr_at = 0.0
        thresh = float(np.quantile(c, 1.0 - target_fpr))

    rng = np.random.default_rng(seed)
    boot_aucs: List[float] = []
    for _ in range(max(50, n_boot)):
        cb = rng.choice(c, size=c.size, replace=True)
        ab = rng.choice(a, size=a.size, replace=True)
        yb = np.concatenate([np.zeros(cb.size, dtype=np.int64), np.ones(ab.size, dtype=np.int64)])
        sb = np.concatenate([cb, ab])
        boot_aucs.append(float(roc_auc_score(yb, sb)))
    lo, hi = np.percentile(boot_aucs, [2.5, 97.5])
    return {
        "auroc": auc_val,
        "auroc_ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "tpr_at_target_fpr": tpr_at,
        "target_fpr": float(target_fpr),
        "threshold": thresh,
    }




def paired_tost(x: "np.ndarray", y: "np.ndarray", delta: float = 0.05, alpha: float = 0.05) -> dict:
    """Two One-Sided Tests (TOST) for paired equivalence within +/- delta."""
    import numpy as _np
    from scipy import stats as _scipy_stats

    diff = _np.asarray(x, dtype=float) - _np.asarray(y, dtype=float)
    n = len(diff)
    if n < 2:
        return {"mean_diff": float(_np.mean(diff)) if n == 1 else 0.0, "p_tost": 1.0, "equivalent": False}
    mean_d = float(_np.mean(diff))
    se = float(_np.std(diff, ddof=1) / _np.sqrt(n))
    if se <= 1e-12:
        eq = abs(mean_d) < delta
        return {"mean_diff": mean_d, "p_tost": 0.0 if eq else 1.0, "equivalent": eq}
    t1 = (mean_d - (-delta)) / se
    t2 = (delta - mean_d) / se
    p1 = float(1.0 - _scipy_stats.t.cdf(t1, df=n - 1))
    p2 = float(1.0 - _scipy_stats.t.cdf(t2, df=n - 1))
    p_tost = max(p1, p2)
    return {"mean_diff": mean_d, "p_tost": p_tost, "equivalent": bool(p_tost < alpha)}
