# -*- coding: utf-8 -*-
"""
Module: paper_7_qformer_phantom_slots.core.telemetry
Mục đích: Đo đạc đầy đủ telemetry cơ chế cho 32-Query Q-Former:
  - Query Effective Rank & Mean Pairwise Cosine Redundancy (phát hiện Query Rank Collapse).
  - Winning-Query Turnover (query nào thắng phép `max_q` ở ITC).
  - Cross-Attention Spatial Hit Rate trên GT boxes & Normalized Entropy.
  - ViT Memory Cosine Drift (FP64 chính xác).
  - POPE Yes/No Accuracy, F1, Yes-Bias và CHAIR_i / CHAIR_s captioning hallucination.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def compute_cosine_drift_fp64(clean_t: torch.Tensor, adv_t: torch.Tensor) -> float:
    c = clean_t.detach().to(torch.float64).reshape(-1, clean_t.shape[-1])
    a = adv_t.detach().to(torch.float64).reshape(-1, adv_t.shape[-1])
    if c.numel() == 0:
        return 0.0
    return float(max(0.0, 1.0 - float(F.cosine_similarity(c, a, dim=-1).mean().item())))


def compute_query_effective_rank_and_redundancy(query_feats: torch.Tensor) -> Dict[str, float]:
    """
    Đo Effective Rank = exp(H(sigma_norm)) và Mean Off-Diagonal Cosine Similarity của K queries [K, D].
    Khi xảy ra Query Rank Collapse, Effective Rank giảm sâu và Redundancy tăng vọt về 1.0.
    """
    q = query_feats.detach().to(torch.float64).cpu()
    if q.ndim == 3:
        q = q[0]
    k_q = int(q.shape[0])
    if k_q < 2:
        return {"effective_rank": 1.0, "normalized_rank": 1.0, "pairwise_cosine_redundancy": 0.0}
    s = torch.linalg.svdvals(q)
    s = torch.clamp(s, min=1e-12)
    p = s / s.sum()
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())

    qn = F.normalize(q, p=2, dim=-1)
    sim = torch.matmul(qn, qn.t())
    eye = torch.eye(k_q, dtype=torch.bool)
    redundancy = float(sim.masked_select(~eye).mean().item())
    return {
        "effective_rank": eff_rank,
        "normalized_rank": float(eff_rank / float(min(q.shape))),
        "pairwise_cosine_redundancy": redundancy,
    }


def compute_qformer_spatial_hit_and_entropy(
    cross_attn_weights: Optional[torch.Tensor],
    grid_hw: Tuple[int, int],
    gt_boxes_xyxy: np.ndarray,
) -> Dict[str, float]:
    """
    Tính Spatial Hit Rate và Normalized Entropy cho trọng số Cross-Attention Q-Former [B, H, Q, 1+N_p].
    """
    if cross_attn_weights is None:
        return {"spatial_hit_rate": 0.0, "cross_attn_entropy": 0.0}
    w = cross_attn_weights.detach().float().cpu()
    # Trung bình qua batch, heads và queries -> [N_keys]
    while w.ndim > 1:
        w = w.mean(dim=0)
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    n_grid = gh * gw
    if w.numel() == n_grid + 1:
        w = w[1:]
    if w.numel() != n_grid or n_grid <= 1:
        return {"spatial_hit_rate": 0.0, "cross_attn_entropy": 0.0}

    p = torch.clamp(w, min=1e-12)
    p = p / p.sum()
    ent = float(-(p * torch.log(p)).sum().item() / math.log(float(n_grid)))

    gt = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if gt.shape[0] == 0:
        return {"spatial_hit_rate": 0.0, "cross_attn_entropy": ent}
    ys = (np.arange(gh, dtype=np.float64) + 0.5) / float(gh)
    xs = (np.arange(gw, dtype=np.float64) + 0.5) / float(gw)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.zeros((gh, gw), dtype=bool)
    for x1, y1, x2, y2 in gt:
        inside |= (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
    hit = float(p.numpy().reshape(gh, gw)[inside].sum())
    return {"spatial_hit_rate": hit, "cross_attn_entropy": ent}


def compute_chair_hallucination(
    generated_captions: Sequence[str],
    present_objects_list: Sequence[Sequence[str]],
    vocabulary: Sequence[str],
) -> Dict[str, float]:
    """
    Tính CHAIR_s (tỷ lệ caption có ít nhất 1 vật thể ảo) và CHAIR_i (tỷ lệ vật thể được nhắc đến là ảo).
    """
    vocab_set: Set[str] = {str(v).strip().lower() for v in vocabulary if str(v).strip()}
    sent_halluc = 0
    total_mentioned = 0
    halluc_mentioned = 0
    n_caps = len(generated_captions)

    for cap, pres in zip(generated_captions, present_objects_list):
        cap_low = f" {str(cap).lower()} "
        pres_set = {str(o).strip().lower() for o in pres}
        mentioned = [obj for obj in vocab_set if f" {obj} " in cap_low or obj in cap_low.split()]
        halluc = [obj for obj in mentioned if obj not in pres_set]
        total_mentioned += len(mentioned)
        halluc_mentioned += len(halluc)
        if halluc:
            sent_halluc += 1

    return {
        "chair_s": float(100.0 * sent_halluc / n_caps) if n_caps > 0 else 0.0,
        "chair_i": float(100.0 * halluc_mentioned / total_mentioned) if total_mentioned > 0 else 0.0,
        "mean_mentioned_objects": float(total_mentioned / n_caps) if n_caps > 0 else 0.0,
    }

