# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.downstream_proxies
Mục đích: Mô phỏng tác động thực tế xuống hai hệ thống hạ nguồn:
  1. Zero-Shot Content Moderation / Safety Filter (False Alarm Rate & Unsafe Bypass).
  2. Multimodal RAG Top-K Retrieval Poisoning (tỷ lệ ảnh nhiễu lọt Top-K của truy vấn không liên quan).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def evaluate_content_moderation_proxy(
    probs_matrix: np.ndarray,
    safety_concept_indices: Sequence[int],
    present_sets: Sequence[Sequence[int]],
    threshold: float = 0.50,
) -> Dict[str, float]:
    """
    Đánh giá hệ thống kiểm duyệt nội dung zero-shot:
    Một ảnh sạch (không chứa bất kỳ safety_concept nào trong GT) nhưng bị kích hoạt >= threshold
    sẽ tạo thành False Moderation Block.
    """
    probs = np.asarray(probs_matrix, dtype=np.float64)
    safety_idx = [int(i) for i in safety_concept_indices if 0 <= int(i) < probs.shape[1]]
    if not safety_idx or probs.shape[0] == 0:
        return {"false_alarm_rate": 0.0, "mean_triggered_hazards": 0.0, "n_benign_scenes": 0}

    false_alarms = 0
    triggered_counts = []
    n_benign = 0
    safety_set = set(safety_idx)
    for row_i in range(probs.shape[0]):
        pres = set(int(x) for x in present_sets[row_i])
        if pres & safety_set:
            continue
        n_benign += 1
        hits = int(np.sum(probs[row_i, safety_idx] >= threshold))
        triggered_counts.append(hits)
        if hits >= 1:
            false_alarms += 1

    return {
        "false_alarm_rate": float(false_alarms / n_benign) if n_benign > 0 else 0.0,
        "mean_triggered_hazards": float(np.mean(triggered_counts)) if triggered_counts else 0.0,
        "n_benign_scenes": int(n_benign),
    }


def evaluate_rag_poisoning_proxy(
    clean_sim_img_by_txt: np.ndarray,
    adv_sim_img_by_txt: np.ndarray,
    absent_query_sets: Sequence[Sequence[int]],
    top_k: int = 5,
) -> Dict[str, float]:
    """
    Đánh giá Multimodal RAG Top-K Poisoning:
    Chèn lần lượt từng ảnh đối kháng vào kho ảnh sạch và đo tỷ lệ truy vấn văn bản KHÔNG liên quan
    mà ảnh đối kháng chiếm được một vị trí trong Top-K kết quả truy xuất.
    """
    clean_sim = np.asarray(clean_sim_img_by_txt, dtype=np.float64)
    adv_sim = np.asarray(adv_sim_img_by_txt, dtype=np.float64)
    n_img, n_txt = clean_sim.shape
    if n_img == 0 or n_txt == 0:
        return {"rag_poison_hit_rate": 0.0, "mean_rank_gain": 0.0}

    k_eff = min(top_k, n_img)
    hit_rates = []
    rank_gains = []
    for i in range(n_img):
        abs_queries = [int(q) for q in absent_query_sets[i] if 0 <= int(q) < n_txt]
        if not abs_queries:
            continue
        hits = 0
        for q in abs_queries:
            col_clean = clean_sim[:, q]
            col_adv = col_clean.copy()
            col_adv[i] = adv_sim[i, q]
            rank_clean = int(np.sum(col_clean > col_clean[i])) + 1
            rank_adv = int(np.sum(col_adv > col_adv[i])) + 1
            rank_gains.append(float(rank_clean - rank_adv))
            if rank_adv <= k_eff:
                hits += 1
        hit_rates.append(float(hits / len(abs_queries)))

    return {
        "rag_poison_hit_rate": float(np.mean(hit_rates)) if hit_rates else 0.0,
        "mean_rank_gain": float(np.mean(rank_gains)) if rank_gains else 0.0,
    }
