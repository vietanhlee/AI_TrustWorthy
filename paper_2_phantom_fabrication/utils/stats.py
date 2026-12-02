# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.utils.stats
Mục đích: Thư viện thống kê suy luận phi tham số & 2 tầng chuẩn xuất bản học thuật
(đồng bộ 100% kiến trúc toán học với `paper_1_aqsm_mechanism.utils.stats`):
  1. Khoảng tin cậy Percentile-Bootstrap 95% (10,000 lần tái lấy mẫu).
  2. Khoảng tin cậy Wilson Score cho tỷ lệ nhị thức (ASR, False Braking Rate).
  3. Paired Wilcoxon Signed-Rank Test + Matched-Pairs Rank-Biserial Correlation (r_rb).
  4. Hiệu chỉnh đa kiểm định Holm-Bonferroni step-down (FWER control).
  5. Phân tích phương sai lặp lại 2x2 Repeated-Measures ANOVA (Factor M x Factor Q)
     kèm Marginal Effects, Partial Eta-Squared (eta_p^2), và Bootstrap 95% CI.
  6. Bộ kiểm định 2 tầng cho thực nghiệm đa hạt giống (Two-Tier Multi-Seed Inference):
     - Tier 1 (Across-Seed Stability): Mean, Sample SD (ddof=1), Min, Max, Range, CV%, SNR_seed.
     - Tier 2a (Within-Seed Per-Image Paired Inference): Wilcoxon + r_rb + Bootstrap 95% CI
       cho TỪNG seed và báo cáo Worst-Case seed.
     - Tier 2b (Inter-Seed Image-Level Consistency): Spearman rho, Pearson r, ICC(2, 1).
     - Tier 2c (Cluster-Pooled Per-Image Mean across seeds vs baseline).
  7. Paired Two One-Sided Tests (Paired TOST) cho kiểm định tương đương (timing invariance).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats


def _safe_finite_float(val: Any) -> Optional[float]:
    """Chuyển đổi giá trị sang float hữu hạn an toàn (tránh NaN/Inf trong JSON)."""
    if val is None:
        return None
    f_val = float(val)
    return f_val if np.isfinite(f_val) else None


def bootstrap_ci_95(
    data: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Tính khoảng tin cậy 95% bằng phương pháp Percentile-Bootstrap Resampling vector hóa."""
    arr = np.asarray(data, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (float(arr[0]), float(arr[0]))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 512):
        stop = min(start + 512, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        boot_means[start:stop] = arr[idx].mean(axis=1)

    lower, upper = np.percentile(boot_means, [2.5, 97.5])
    return (round(float(lower), 4), round(float(upper), 4))


def compute_rank_biserial_paired(diff: np.ndarray) -> float:
    """
    Tính Matched-Pairs Rank-Biserial Correlation (r_rb) từ hiệu ghép cặp trên từng ảnh:
      r_rb = (W+ - W-) / (W+ + W-)
    """
    arr = np.asarray(diff, dtype=np.float64)
    nonzero = arr[np.isfinite(arr) & (arr != 0.0)]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    total_rank_sum = float(np.sum(ranks))
    if total_rank_sum <= 0.0:
        return 0.0
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    return float((w_pos - w_neg) / total_rank_sum)


def holm_bonferroni_adjust(
    p_values: Union[Dict[str, Optional[float]], Sequence[Optional[float]]],
) -> Union[Dict[str, Optional[float]], List[Optional[float]]]:
    """
    Hiệu chỉnh đa kiểm định Holm-Bonferroni step-down bảo toàn Family-Wise Error Rate.
    Hỗ trợ linh hoạt cả `Dict[str, Optional[float]]` lẫn `Sequence[Optional[float]]`.
    """
    is_dict = isinstance(p_values, dict)
    if is_dict:
        items = list(p_values.items())
    else:
        items = list(enumerate(p_values))

    valid_items = [
        (k, float(v))
        for k, v in items
        if v is not None and np.isfinite(float(v))
    ]
    m = len(valid_items)
    adjusted_map: Dict[Any, Optional[float]] = {k: None for k, _ in items}
    if m > 0:
        sorted_items = sorted(valid_items, key=lambda kv: kv[1])
        running_max = 0.0
        for rank_idx, (key, p_raw) in enumerate(sorted_items):
            cand = min(1.0, p_raw * float(m - rank_idx))
            running_max = max(running_max, cand)
            adjusted_map[key] = float(running_max)

    if is_dict:
        return adjusted_map
    return [adjusted_map[i] for i in range(len(items))]


def save_per_image_telemetry(
    records: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> Path:
    """Lưu trữ kết quả chi tiết từng ảnh ra file JSONL phục vụ thẩm định khoa học."""
    p = Path(output_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in records:
            clean_r = {}
            for k, v in r.items():
                if isinstance(v, (np.integer, int)):
                    clean_r[k] = int(v)
                elif isinstance(v, (np.floating, float)):
                    fv = float(v)
                    clean_r[k] = fv if np.isfinite(fv) else None
                elif isinstance(v, np.ndarray):
                    clean_r[k] = v.tolist()
                else:
                    clean_r[k] = v
            f.write(json.dumps(clean_r, allow_nan=False) + "\n")
    return p


def wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Tính khoảng tin cậy Wilson Score cho tỷ lệ nhị thức p = successes / total."""
    if total <= 0:
        return (0.0, 0.0)

    p_hat = successes / total
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    denom = 1.0 + (z ** 2) / total
    center = (p_hat + (z ** 2) / (2.0 * total)) / denom
    half_width = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * total)) / total)) / denom

    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return (round(float(low), 4), round(float(high), 4))


def paired_diff_test(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Kiểm định khác biệt ghép cặp (a - b): mean, std, median, IQR, Bootstrap 95% CI, Wilcoxon p và r_rb."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff = arr_a[mask] - arr_b[mask]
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
            "is_significant_05": False,
        }

    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    q25, med, q75 = np.percentile(diff, [25.0, 50.0, 75.0])
    ci_low, ci_high = bootstrap_ci_95(diff, n_boot=n_boot, seed=seed)

    if np.all(diff == 0.0):
        p_val = 1.0
    else:
        try:
            res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(res.pvalue)
        except Exception:
            res = stats.ttest_rel(arr_a[mask], arr_b[mask])
            p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    r_rb = compute_rank_biserial_paired(diff)
    return {
        "n": n,
        "mean_diff": round(mean_diff, 4),
        "std_diff": round(std_diff, 4),
        "median_diff": round(float(med), 4),
        "iqr_diff": [round(float(q25), 4), round(float(q75), 4)],
        "ci_95": [ci_low, ci_high],
        "p_value": p_val,
        "rank_biserial_r": round(r_rb, 4),
        "is_significant_05": bool(np.isfinite(p_val) and p_val < 0.05),
    }


def paired_bootstrap_wilcoxon(
    reference: Sequence[float],
    comparison: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Tính chênh lệch ghép cặp (comparison - reference), percentile-bootstrap 95% CI,
    Wilcoxon signed-rank hai phía và rank-biserial correlation r_rb.
    Bắt buộc hai dãy phải cùng kích thước và hữu hạn tuyệt đối.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cmp = np.asarray(comparison, dtype=np.float64)
    if ref.ndim != 1 or cmp.ndim != 1 or ref.shape != cmp.shape:
        raise ValueError("Paired inputs must be one-dimensional arrays of equal length")
    if ref.size == 0:
        raise ValueError("At least one paired observation is required")
    if not np.isfinite(ref).all() or not np.isfinite(cmp).all():
        raise ValueError("Paired inputs must contain only finite values")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")

    diff = cmp - ref
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 256):
        stop = min(start + 256, n_boot)
        indices = rng.integers(0, diff.size, size=(stop - start, diff.size))
        boot[start:stop] = diff[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
    q25, med, q75 = np.percentile(diff, [25.0, 50.0, 75.0])

    if np.all(diff == 0):
        p_value = 1.0
        statistic = 0.0
    else:
        result = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox", method="auto")
        p_value = float(result.pvalue)
        statistic = float(result.statistic)

    return {
        "n_pairs": int(diff.size),
        "mean_difference": float(diff.mean()),
        "std_difference": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
        "median_difference": float(med),
        "iqr_difference": [float(q25), float(q75)],
        "ci95": [float(ci_low), float(ci_high)],
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value": p_value,
        "rank_biserial_r": compute_rank_biserial_paired(diff),
    }


def repeated_measures_2x2_anova(
    y_00: Sequence[float],
    y_11: Sequence[float],
    y_10: Sequence[float],
    y_01: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Phân tích phương sai Repeated-Measures 2x2 chuẩn mực cho thiết kế phẫu thuật nhân quả:
      - Factor M (Encoder Memory: 0=Clean, 1=Adv)
      - Factor Q (Query Prior: 0=Clean, 1=Adv)
      - y_00=Clean, y_01=Query-Only, y_10=Memory-Only, y_11=Full Attack.
    Trả về Marginal Effects (ME_M, ME_Q, Interaction) + 95% Bootstrap CI + Partial eta_p^2 + Bảng ANOVA.
    """
    ya_raw = np.asarray(y_00, dtype=np.float64)
    yb_raw = np.asarray(y_11, dtype=np.float64)
    yc_raw = np.asarray(y_10, dtype=np.float64)
    yd_raw = np.asarray(y_01, dtype=np.float64)

    valid = np.isfinite(ya_raw) & np.isfinite(yb_raw) & np.isfinite(yc_raw) & np.isfinite(yd_raw)
    ya, yb, yc, yd = ya_raw[valid], yb_raw[valid], yc_raw[valid], yd_raw[valid]
    n = int(ya.size)
    if n < 2:
        raise ValueError(f"Số mẫu hợp lệ không đủ cho Repeated-Measures 2x2 ANOVA (N={n})")

    vec_me_M = 0.5 * ((yc - ya) + (yb - yd))
    vec_me_Q = 0.5 * ((yd - ya) + (yb - yc))
    vec_inter = 0.5 * ((yb - yc) - (yd - ya))
    vec_total = yb - ya

    mean_me_M = float(np.mean(vec_me_M))
    mean_me_Q = float(np.mean(vec_me_Q))
    mean_inter = float(np.mean(vec_inter))
    mean_total = float(np.mean(vec_total))

    ci_M = list(bootstrap_ci_95(vec_me_M, n_boot=n_boot, seed=seed))
    ci_Q = list(bootstrap_ci_95(vec_me_Q, n_boot=n_boot, seed=seed + 1))
    ci_Inter = list(bootstrap_ci_95(vec_inter, n_boot=n_boot, seed=seed + 2))
    ci_Total = list(bootstrap_ci_95(vec_total, n_boot=n_boot, seed=seed + 3))

    y_mat = np.zeros((n, 2, 2), dtype=np.float64)
    y_mat[:, 0, 0] = ya
    y_mat[:, 0, 1] = yd
    y_mat[:, 1, 0] = yc
    y_mat[:, 1, 1] = yb

    grand_mean = np.mean(y_mat)
    cell_means = np.mean(y_mat, axis=0)
    m_means = np.mean(y_mat, axis=(0, 2))
    q_means = np.mean(y_mat, axis=(0, 1))

    ss_M = float(2 * n * np.sum((m_means - grand_mean) ** 2))
    ss_Q = float(2 * n * np.sum((q_means - grand_mean) ** 2))
    ss_inter = float(n * np.sum((cell_means - m_means[:, None] - q_means[None, :] + grand_mean) ** 2))

    subj_mean = np.mean(y_mat, axis=(1, 2), keepdims=True)
    ss_subjects = float(4 * np.sum((subj_mean - grand_mean) ** 2))

    m_subj = np.mean(y_mat, axis=2)
    ss_err_M = float(2 * np.sum((m_subj - m_means[None, :] - subj_mean[:, :, 0] + grand_mean) ** 2))

    q_subj = np.mean(y_mat, axis=1)
    ss_err_Q = float(2 * np.sum((q_subj - q_means[None, :] - subj_mean[:, 0, :] + grand_mean) ** 2))

    resid_inter = (
        y_mat
        - m_subj[:, :, None]
        - q_subj[:, None, :]
        - cell_means[None, :, :]
        + m_means[None, :, None]
        + q_means[None, None, :]
        + subj_mean
        - grand_mean
    )
    ss_err_inter = float(np.sum(resid_inter ** 2))
    ss_total_all = float(np.sum((y_mat - grand_mean) ** 2))

    df_eff = 1
    df_err = n - 1
    f_M = (ss_M / df_eff) / max(ss_err_M / df_err, 1e-12)
    f_Q = (ss_Q / df_eff) / max(ss_err_Q / df_err, 1e-12)
    f_inter = (ss_inter / df_eff) / max(ss_err_inter / df_err, 1e-12)

    p_M = float(1.0 - stats.f.cdf(f_M, df_eff, df_err))
    p_Q = float(1.0 - stats.f.cdf(f_Q, df_eff, df_err))
    p_inter = float(1.0 - stats.f.cdf(f_inter, df_eff, df_err))

    ss_cond = max(ss_M + ss_Q + ss_inter, 1e-12)
    l1_sum = max(abs(mean_me_M) + abs(mean_me_Q) + abs(mean_inter), 1e-12)
    signed_denom = mean_total if abs(mean_total) > 1e-12 else 1.0

    return {
        "N": n,
        "df": [df_eff, df_err],
        "marginal_effects": {
            "ME_M": mean_me_M,
            "ME_M_ci95": ci_M,
            "ME_Q": mean_me_Q,
            "ME_Q_ci95": ci_Q,
            "Interaction_MxQ": mean_inter,
            "Interaction_ci95": ci_Inter,
            "Total_Y11_minus_Y00": mean_total,
            "Total_ci95": ci_Total,
        },
        "attribution_shares": {
            "signed_fraction_of_total_pct": {
                "Memory_M": float(mean_me_M / signed_denom * 100.0),
                "Query_Q": float(mean_me_Q / signed_denom * 100.0),
            },
            "l1_marginal_share_pct": {
                "Memory_M": float(abs(mean_me_M) / l1_sum * 100.0),
                "Query_Q": float(abs(mean_me_Q) / l1_sum * 100.0),
                "Interaction_MxQ": float(abs(mean_inter) / l1_sum * 100.0),
            },
            "anova_condition_ss_share_pct": {
                "Memory_M": float(ss_M / ss_cond * 100.0),
                "Query_Q": float(ss_Q / ss_cond * 100.0),
                "Interaction_MxQ": float(ss_inter / ss_cond * 100.0),
            },
            "partial_eta_squared": {
                "Memory_M": float(ss_M / max(ss_M + ss_err_M, 1e-12)),
                "Query_Q": float(ss_Q / max(ss_Q + ss_err_Q, 1e-12)),
                "Interaction_MxQ": float(ss_inter / max(ss_inter + ss_err_inter, 1e-12)),
            },
        },
        "anova_table": {
            "SS_subjects": ss_subjects,
            "SS_total": ss_total_all,
            "Memory_M": {"SS": ss_M, "SS_err": ss_err_M, "F": float(f_M), "p": p_M},
            "Query_Q": {"SS": ss_Q, "SS_err": ss_err_Q, "F": float(f_Q), "p": p_Q},
            "Interaction_MxQ": {"SS": ss_inter, "SS_err": ss_err_inter, "F": float(f_inter), "p": p_inter},
        },
    }


def summarize_across_seed_stability(
    seed_values: Sequence[float],
    baseline_value: Optional[float] = None,
) -> Dict[str, Any]:
    """Tier 1 (Across-Seed Stability): Mean, Sample Std (ddof=1), Min, Max, Range, CV%, SNR_seed."""
    arr = np.asarray(seed_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_seeds = int(arr.size)
    if n_seeds == 0:
        return {
            "n_seeds": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "range": None,
            "median": None,
            "cv_pct": None,
            "zero_seed_variance": True,
            "baseline_value": _safe_finite_float(baseline_value),
            "signed_diff_mean": None,
            "abs_effect_mean": None,
            "snr_seed": None,
        }

    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n_seeds > 1 else 0.0
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    range_v = float(max_v - min_v)
    median_v = float(np.median(arr))
    cv_pct = float(abs(std_v / mean_v) * 100.0) if abs(mean_v) > 1e-12 else None
    zero_var = bool(std_v <= 1e-12)

    base_clean = _safe_finite_float(baseline_value)
    signed_diff = float(mean_v - base_clean) if base_clean is not None else None
    abs_effect = float(abs(signed_diff)) if signed_diff is not None else None
    snr_seed = float(abs_effect / std_v) if (abs_effect is not None and not zero_var) else None

    return {
        "n_seeds": n_seeds,
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "range": range_v,
        "median": median_v,
        "cv_pct": cv_pct,
        "zero_seed_variance": zero_var,
        "baseline_value": base_clean,
        "signed_diff_mean": signed_diff,
        "abs_effect_mean": abs_effect,
        "snr_seed": snr_seed,
    }


def compute_inter_seed_consistency(
    per_image_vectors_by_seed: Dict[Any, Sequence[float]],
) -> Dict[str, Any]:
    """Tier 2b: Đánh giá đồng thuận giữa các seed bằng Spearman rho, Pearson r và ICC(2, 1)."""
    seed_keys = list(per_image_vectors_by_seed.keys())
    k_seeds = len(seed_keys)
    empty = {
        "n_seeds": k_seeds,
        "n_valid_images": 0,
        "pairwise_spearman": {},
        "pairwise_pearson": {},
        "mean_pairwise_spearman_rho": None,
        "min_pairwise_spearman_rho": None,
        "mean_pairwise_pearson_r": None,
        "min_pairwise_pearson_r": None,
        "icc_2_1": None,
    }
    if k_seeds < 2:
        return empty

    cols = [np.asarray(per_image_vectors_by_seed[k], dtype=np.float64) for k in seed_keys]
    min_len = min(c.shape[0] for c in cols)
    if min_len < 2:
        return empty

    mat = np.column_stack([c[:min_len] for c in cols])
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n_valid = int(mat.shape[0])
    if n_valid < 2:
        empty["n_valid_images"] = n_valid
        return empty

    pairwise_spearman: Dict[str, Optional[float]] = {}
    pairwise_pearson: Dict[str, Optional[float]] = {}
    spearman_vals: List[float] = []
    pearson_vals: List[float] = []

    for i in range(k_seeds):
        for j in range(i + 1, k_seeds):
            pair_name = f"{seed_keys[i]}_vs_{seed_keys[j]}"
            vi, vj = mat[:, i], mat[:, j]
            const_i = bool(np.std(vi) <= 1e-12)
            const_j = bool(np.std(vj) <= 1e-12)
            if const_i and const_j:
                rho = 1.0 if np.allclose(vi, vj) else None
                pear = 1.0 if np.allclose(vi, vj) else None
            elif const_i or const_j:
                rho, pear = None, None
            else:
                rho = _safe_finite_float(stats.spearmanr(vi, vj).statistic)
                pear = _safe_finite_float(stats.pearsonr(vi, vj).statistic)
            pairwise_spearman[pair_name] = rho
            pairwise_pearson[pair_name] = pear
            if rho is not None:
                spearman_vals.append(rho)
            if pear is not None:
                pearson_vals.append(pear)

    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_r = float(k_seeds * np.sum((row_means - grand_mean) ** 2))
    ss_c = float(n_valid * np.sum((col_means - grand_mean) ** 2))
    ss_tot = float(np.sum((mat - grand_mean) ** 2))
    ss_e = max(0.0, ss_tot - ss_r - ss_c)

    ms_r = ss_r / float(n_valid - 1)
    ms_c = ss_c / float(k_seeds - 1)
    ms_e = ss_e / float((n_valid - 1) * (k_seeds - 1))
    denom = ms_r + (k_seeds - 1) * ms_e + (k_seeds * (ms_c - ms_e)) / float(n_valid)
    if ss_tot <= 1e-15:
        icc_val: Optional[float] = 1.0
    elif denom <= 1e-15:
        icc_val = None
    else:
        icc_val = _safe_finite_float((ms_r - ms_e) / denom)

    return {
        "n_seeds": k_seeds,
        "n_valid_images": n_valid,
        "pairwise_spearman": pairwise_spearman,
        "pairwise_pearson": pairwise_pearson,
        "mean_pairwise_spearman_rho": float(np.mean(spearman_vals)) if spearman_vals else None,
        "min_pairwise_spearman_rho": float(np.min(spearman_vals)) if spearman_vals else None,
        "mean_pairwise_pearson_r": float(np.mean(pearson_vals)) if pearson_vals else None,
        "min_pairwise_pearson_r": float(np.min(pearson_vals)) if pearson_vals else None,
        "icc_2_1": icc_val,
    }


def evaluate_multiseed_statistical_evidence(
    baseline_per_image_by_seed: Dict[Any, Sequence[float]],
    comparison_per_image_by_seed: Dict[Any, Sequence[float]],
    seed_scalar_summary: Optional[Dict[Any, float]] = None,
    baseline_scalar: Optional[float] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bộ kiểm định thống kê 2 tầng chuẩn Paper 1 cho thực nghiệm đa seed:
      - Tier 1: Across-Seed Stability (Mean, Sample SD ddof=1, Range, CV%, SNR_seed).
      - Tier 2a: Within-Seed Paired Image-Level Inference (Wilcoxon + r_rb + Bootstrap 95% CI)
                 trên từng seed độc lập và tổng hợp Worst-Case Seed.
      - Tier 2b: Pooled-Across-Seeds Paired Inference (sau khi ghép toàn bộ ảnh của mọi seed).
      - Tier 2c: Inter-Seed Consistency (Spearman rho & ICC(2,1) khi cùng cohort).
    """
    seed_keys = list(comparison_per_image_by_seed.keys())
    scalar_tier1 = None
    if seed_scalar_summary:
        ordered = [seed_scalar_summary[k] for k in seed_keys if k in seed_scalar_summary]
        scalar_tier1 = summarize_across_seed_stability(ordered, baseline_value=baseline_scalar)

    per_seed_paired: Dict[str, Dict[str, Any]] = {}
    per_seed_mean_deltas: List[float] = []
    pooled_ref_list: List[np.ndarray] = []
    pooled_cmp_list: List[np.ndarray] = []
    worst_seed_id: Optional[str] = None
    worst_tuple: Optional[Tuple[float, float]] = None

    for idx_s, s_key in enumerate(seed_keys):
        s_str = str(s_key)
        ref_arr = np.asarray(baseline_per_image_by_seed.get(s_key, []), dtype=np.float64)
        cmp_arr = np.asarray(comparison_per_image_by_seed[s_key], dtype=np.float64)
        n_pair = min(ref_arr.size, cmp_arr.size)
        if n_pair == 0:
            per_seed_paired[s_str] = {"n_pairs": 0, "mean_difference": None, "wilcoxon_p_value": None}
            continue
        r_sub = ref_arr[:n_pair]
        c_sub = cmp_arr[:n_pair]
        valid = np.isfinite(r_sub) & np.isfinite(c_sub)
        r_v, c_v = r_sub[valid], c_sub[valid]
        if r_v.size == 0:
            per_seed_paired[s_str] = {"n_pairs": 0, "mean_difference": None, "wilcoxon_p_value": None}
            continue

        res = paired_bootstrap_wilcoxon(r_v, c_v, n_boot=n_boot, seed=seed + idx_s)
        per_seed_paired[s_str] = res
        per_seed_mean_deltas.append(float(res["mean_difference"]))
        pooled_ref_list.append(r_v)
        pooled_cmp_list.append(c_v)

        cand = (float(res["wilcoxon_p_value"]), -abs(float(res["mean_difference"])))
        if worst_tuple is None or cand > worst_tuple:
            worst_tuple = cand
            worst_seed_id = s_str

    per_image_delta_tier1 = summarize_across_seed_stability(per_seed_mean_deltas, baseline_value=0.0)

    valid_seed_results = [v for v in per_seed_paired.values() if v.get("wilcoxon_p_value") is not None]
    if valid_seed_results and worst_seed_id is not None:
        worst_res = per_seed_paired[worst_seed_id]
        worst_summary = {
            "worst_seed_id": worst_seed_id,
            "worst_seed_max_wilcoxon_p": max(float(v["wilcoxon_p_value"]) for v in valid_seed_results),
            "worst_seed_min_abs_mean_diff": min(abs(float(v["mean_difference"])) for v in valid_seed_results),
            "worst_seed_min_abs_rank_biserial_r": min(abs(float(v["rank_biserial_r"])) for v in valid_seed_results),
            "worst_seed_ci95": worst_res.get("ci95"),
            "all_seeds_p_lt_005": all(float(v["wilcoxon_p_value"]) < 0.05 for v in valid_seed_results),
            "all_seeds_p_lt_001": all(float(v["wilcoxon_p_value"]) < 0.001 for v in valid_seed_results),
        }
    else:
        worst_summary = {
            "worst_seed_id": None,
            "worst_seed_max_wilcoxon_p": None,
            "worst_seed_min_abs_mean_diff": None,
            "worst_seed_min_abs_rank_biserial_r": None,
            "worst_seed_ci95": [None, None],
            "all_seeds_p_lt_005": False,
            "all_seeds_p_lt_001": False,
        }

    if pooled_ref_list and pooled_cmp_list:
        all_ref = np.concatenate(pooled_ref_list)
        all_cmp = np.concatenate(pooled_cmp_list)
        pooled_paired = paired_bootstrap_wilcoxon(all_ref, all_cmp, n_boot=n_boot, seed=seed + 100)
    else:
        pooled_paired = {"n_pairs": 0, "mean_difference": None, "wilcoxon_p_value": None}

    consistency = compute_inter_seed_consistency(comparison_per_image_by_seed)

    return {
        "tier1_scalar_stability": scalar_tier1,
        "tier1_per_image_delta_stability": per_image_delta_tier1,
        "tier2_per_seed_paired_tests": per_seed_paired,
        "tier2_worst_seed_summary": worst_summary,
        "tier2_pooled_image_paired": pooled_paired,
        "tier2_inter_seed_consistency": consistency,
    }


def compute_paired_tost_equivalence(
    values_a: Sequence[float],
    values_b: Sequence[float],
    bound: float = 1.0,
    alpha: float = 0.05,
    metric_unit: str = "ms",
) -> Dict[str, Any]:
    """
    Kiểm định tương đương cặp (Paired Two One-Sided Tests - TOST) dùng để chứng minh
    tính bất biến độ trễ (Timing Invariance) trên RT-DETR giữa Clean và Attack.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = int(diff.size)
    if n < 2:
        return {"n": n, "is_equivalent": False, "p_tost": None, "bound": bound, "unit": metric_unit}

    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    se = std_d / np.sqrt(n)
    df = n - 1
    if se <= 1e-12:
        is_eq = bool(abs(mean_d) < bound)
        return {
            "n": n,
            "mean_diff": mean_d,
            "se": 0.0,
            "df": df,
            "bound": bound,
            "unit": metric_unit,
            "ci_90": [mean_d, mean_d],
            "p_tost": 0.0 if is_eq else 1.0,
            "is_equivalent": is_eq,
            "alpha": alpha,
        }

    t1 = (mean_d - (-bound)) / se
    p1 = float(1.0 - stats.t.cdf(t1, df=df))
    t2 = (mean_d - bound) / se
    p2 = float(stats.t.cdf(t2, df=df))
    p_tost = max(p1, p2)
    t_crit = float(stats.t.ppf(1.0 - alpha, df=df))
    ci_90 = [float(mean_d - t_crit * se), float(mean_d + t_crit * se)]

    return {
        "n": n,
        "mean_diff": mean_d,
        "se": float(se),
        "df": df,
        "bound": bound,
        "unit": metric_unit,
        "ci_90": ci_90,
        "t1": float(t1),
        "p1": p1,
        "t2": float(t2),
        "p2": p2,
        "p_tost": p_tost,
        "is_equivalent": bool(p_tost < alpha),
        "alpha": alpha,
    }
