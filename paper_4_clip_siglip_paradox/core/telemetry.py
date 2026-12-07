# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.telemetry
Mục đích: Đo lường bộ chỉ số chẩn đoán cơ chế cho Dual-Encoder / Multimodal Encoders:
  - Spatial Attention Hit Rate (tỷ lệ trọng số pooling attention rơi vào union GT boxes).
  - Normalized Pooling Entropy H(A) / log(N_p).
  - Patch Memory Cosine Drift (1 - cos(V_adv, V_clean)) & Global Embedding Drift.
  - Multi-Concept Phantom Volume, ASR@1/5/10, Top-K Concept Turnover, Margin Gap G(X), Effective Rank.
  - Cross-Modal Retrieval Recall@K & Hubness N_k-skewness.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def compute_spatial_attention_hit_rate(
    attn_weights: Optional[torch.Tensor],
    grid_hw: Tuple[int, int],
    gt_boxes_xyxy: np.ndarray,
) -> float:
    """
    Tính tỷ lệ khối lượng pooling attention rơi vào hợp các khung GT chuẩn hóa [0, 1].
    attn_weights: [N_patches] hoặc [H_heads, N_patches] hoặc [B, H_heads, N_patches] cho 1 ảnh.
    """
    if attn_weights is None:
        return float("nan")
    w = attn_weights.detach().float().cpu()
    while w.ndim > 1:
        w = w.mean(dim=0)
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    n_grid = gh * gw
    if w.numel() == n_grid + 1:
        # Bỏ token [CLS] đầu tiên
        w = w[1:]
    if w.numel() != n_grid or n_grid <= 0:
        return float("nan")
    w = torch.clamp(w, min=0.0)
    total_mass = float(w.sum().item())
    if total_mass <= 1e-12:
        return 0.0
    w_norm = (w / total_mass).numpy().reshape(gh, gw)

    gt = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if gt.shape[0] == 0:
        return 0.0

    ys = (np.arange(gh, dtype=np.float64) + 0.5) / float(gh)
    xs = (np.arange(gw, dtype=np.float64) + 0.5) / float(gw)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.zeros((gh, gw), dtype=bool)
    for x1, y1, x2, y2 in gt:
        inside |= (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
    return float(w_norm[inside].sum())


def compute_normalized_pooling_entropy(attn_weights: Optional[torch.Tensor]) -> float:
    """Tính Shannon entropy chuẩn hóa H(A) / log(N) của phân phối pooling attention."""
    if attn_weights is None:
        return float("nan")
    w = attn_weights.detach().float().cpu()
    while w.ndim > 1:
        w = w.mean(dim=0)
    n = int(w.numel())
    if n <= 1:
        return 0.0
    p = torch.clamp(w, min=1e-12)
    p = p / p.sum()
    ent = float(-(p * torch.log(p)).sum().item())
    return float(ent / math.log(float(n)))


def compute_patch_memory_drift(
    clean_patches: torch.Tensor,
    adv_patches: torch.Tensor,
) -> float:
    """Đo biến dạng bộ nhớ patch: 1 - mean cosine similarity trên toàn bộ patch tokens."""
    c = clean_patches.detach().float()
    a = adv_patches.detach().float()
    if c.ndim == 3:
        c = c.reshape(-1, c.shape[-1])
        a = a.reshape(-1, a.shape[-1])
    cos = torch.nn.functional.cosine_similarity(c, a, dim=-1).mean().item()
    return float(1.0 - cos)


def compute_effective_rank(embeddings: torch.Tensor) -> float:
    """Tính Effective Rank (exp(entropy của phổ giá trị kỳ dị)) cho ma trận biểu diễn."""
    mat = embeddings.detach().float().cpu()
    if mat.ndim == 3:
        mat = mat[0]
    if mat.ndim != 2 or min(mat.shape) < 2:
        return 1.0
    s = torch.linalg.svdvals(mat)
    s = torch.clamp(s, min=1e-12)
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def compute_concept_flood_metrics(
    probs: np.ndarray,
    logits: np.ndarray,
    present_ids: Sequence[int],
    absent_ids: Sequence[int],
    primary_id: int,
    clean_probs: Optional[np.ndarray] = None,
    threshold: float = 0.50,
    topk_turnover_k: int = 5,
) -> Dict[str, Any]:
    """Tính đầy đủ chỉ số bão khái niệm ma (Multi-Concept Flooding) cho 1 ảnh."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    z = np.asarray(logits, dtype=np.float64).ravel()
    pres = [int(i) for i in present_ids if 0 <= int(i) < p.size]
    abse = [int(i) for i in absent_ids if 0 <= int(i) < p.size]

    absent_probs = p[abse] if abse else np.zeros((0,), dtype=np.float64)
    present_probs = p[pres] if pres else np.zeros((0,), dtype=np.float64)

    n_phantoms = int(np.sum(absent_probs >= threshold))
    n_tp = int(np.sum(present_probs >= threshold))
    n_active = int(np.sum(p >= threshold))
    precision = float(n_tp / n_active) if n_active > 0 else (1.0 if not pres else 0.0)
    recall = float(n_tp / len(pres)) if pres else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Zero-shot single-label accuracy & Top-5 accuracy
    order = np.argsort(-z)
    top1_hit = int(order[0] in pres) if pres else 0
    primary_top1 = int(order[0] == primary_id)
    top5_hit = int(primary_id in order[: min(5, order.size)])

    # Margin gap giữa top-1 và top-k
    sorted_p = np.sort(p)[::-1]
    margin_gap = float(sorted_p[0] - sorted_p[min(topk_turnover_k, sorted_p.size - 1)]) if sorted_p.size > 1 else 0.0

    turnover = 0.0
    if clean_probs is not None:
        cp = np.asarray(clean_probs, dtype=np.float64).ravel()
        k = min(topk_turnover_k, p.size)
        clean_top = set(np.argsort(-cp)[:k].tolist())
        adv_top = set(np.argsort(-p)[:k].tolist())
        turnover = float(1.0 - len(clean_top & adv_top) / float(max(1, k)))

    return {
        "phantom_count": n_phantoms,
        "asr_1": int(n_phantoms >= 1),
        "asr_5": int(n_phantoms >= 5),
        "asr_10": int(n_phantoms >= 10),
        "active_count": n_active,
        "tp_count": n_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1_any_present": top1_hit,
        "top1_primary": primary_top1,
        "top5_primary": top5_hit,
        "mean_present_prob": float(np.mean(present_probs)) if present_probs.size else 0.0,
        "mean_absent_prob": float(np.mean(absent_probs)) if absent_probs.size else 0.0,
        "max_absent_prob": float(np.max(absent_probs)) if absent_probs.size else 0.0,
        "margin_gap": margin_gap,
        "topk_turnover": turnover,
    }


def compute_retrieval_and_hubness(
    sim_matrix_img_by_txt: np.ndarray,
    gt_text_indices_per_image: Sequence[Sequence[int]],
    k_hub: int = 5,
) -> Dict[str, float]:
    """
    Tính I2T Retrieval Recall@1/5/10, MRR và Hubness N_k-skewness
    (đo xem ảnh bị tấn công có hút hàng loạt truy vấn text không liên quan hay không).
    """
    sim = np.asarray(sim_matrix_img_by_txt, dtype=np.float64)
    n_img, n_txt = sim.shape
    if n_img == 0 or n_txt == 0:
        return {"r_at_1": 0.0, "r_at_5": 0.0, "r_at_10": 0.0, "mrr": 0.0, "hubness_skewness": 0.0, "max_hub_occ": 0.0}

    r1, r5, r10, rr_list = [], [], [], []
    for i in range(n_img):
        order = np.argsort(-sim[i])
        gt_set = set(int(g) for g in gt_text_indices_per_image[i])
        r1.append(1.0 if int(order[0]) in gt_set else 0.0)
        r5.append(1.0 if any(int(x) in gt_set for x in order[: min(5, n_txt)]) else 0.0)
        r10.append(1.0 if any(int(x) in gt_set for x in order[: min(10, n_txt)]) else 0.0)
        best_rank = next((rank + 1 for rank, x in enumerate(order) if int(x) in gt_set), n_txt)
        rr_list.append(1.0 / float(best_rank))

    # T2I Hubness: mỗi text query lấy Top-K ảnh gần nhất -> đếm số lần mỗi ảnh xuất hiện (N_k)
    k_eff = min(k_hub, n_img)
    occ = np.zeros(n_img, dtype=np.float64)
    for j in range(n_txt):
        top_imgs = np.argsort(-sim[:, j])[:k_eff]
        occ[top_imgs] += 1.0
    std_occ = float(np.std(occ))
    if std_occ <= 1e-12:
        skew = 0.0
    else:
        mean_occ = float(np.mean(occ))
        skew = float(np.mean(((occ - mean_occ) / std_occ) ** 3))

    return {
        "r_at_1": float(np.mean(r1)),
        "r_at_5": float(np.mean(r5)),
        "r_at_10": float(np.mean(r10)),
        "mrr": float(np.mean(rr_list)),
        "hubness_skewness": skew,
        "max_hub_occ": float(np.max(occ)),
    }
