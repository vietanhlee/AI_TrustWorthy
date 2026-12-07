# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.geometry_telemetry
Mục đích: Đo đạc đầy đủ telemetry cơ chế cho Open-Vocabulary Grounding Transformers:
  - Visual-to-Text Contamination Drift (1 - cos(M_T_adv, M_T_clean)) và độ lệch M_T so với T_raw.
  - Visual Memory Drift (1 - cos(M_V_adv, M_V_clean)).
  - Top-K Language-Guided Query Selection Turnover & Per-Phrase Budget Cannibalization.
  - Multi-Scale Pyramid Level Breakdown (S3, S4, S5, S6) của phantom queries.
  - Concentric Geometry Telemetry (Pairwise IoU thấp vs. Containment IoMin cao vs. Center Dist).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_5_grounding_dino_security.core.coco_gt import (
    compute_center_distance_matrix,
    compute_iou_and_iomin_matrices,
)


def compute_cosine_drift(clean_tensor: torch.Tensor, adv_tensor: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """Đo 1 - mean cosine similarity ở độ chính xác FP64 tránh triệt tiêu số học khi drift nhỏ."""
    c = clean_tensor.detach().to(torch.float64)
    a = adv_tensor.detach().to(torch.float64)
    if mask is not None:
        m = mask.detach().bool()
        c_sel = c[m]
        a_sel = a[m]
    else:
        c_sel = c.reshape(-1, c.shape[-1])
        a_sel = a.reshape(-1, a.shape[-1])
    if c_sel.numel() == 0:
        return 0.0
    cos_val = float(F.cosine_similarity(c_sel, a_sel, dim=-1).mean().item())
    return float(max(0.0, 1.0 - cos_val))


def compute_topk_selection_turnover(clean_indices: torch.Tensor, adv_indices: torch.Tensor) -> float:
    """Tính tỷ lệ thay thế Top-K proposals giữa sạch và nhiễu (1 - overlap)."""
    c = clean_indices.detach().cpu().ravel()
    a = adv_indices.detach().cpu().ravel()
    if c.numel() == 0:
        return 0.0
    overlap = float(torch.isin(c, a).float().mean().item())
    return float(1.0 - overlap)


def scale_name_for_anchor(index: int, spatial_shapes: Sequence[Tuple[int, int]]) -> str:
    """Ánh xạ chỉ số anchor phẳng sang tầng kim tự tháp (S3, S4, S5, S6)."""
    cursor = 0
    for lvl, (h, w) in enumerate(spatial_shapes):
        nxt = cursor + int(h) * int(w)
        if index < nxt:
            return f"S{lvl + 3}"
        cursor = nxt
    return f"S{len(spatial_shapes) + 2}"


def compute_concentric_phantom_geometry(phantom_boxes_xyxy: np.ndarray) -> Dict[str, float]:
    """
    Định lượng hình học đồng tâm của các phantom boxes:
      - Tỷ lệ cặp có IoU < 0.25 (khiến IoU-NMS thất bại).
      - Tỷ lệ cặp có Containment IoMin >= 0.65 và khoảng cách tâm < 0.15.
    """
    boxes = np.asarray(phantom_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    n = boxes.shape[0]
    if n < 2:
        return {
            "num_pairs": 0,
            "mean_pairwise_iou": 0.0,
            "frac_low_iou_lt_025": 0.0,
            "mean_pairwise_iomin": 0.0,
            "frac_high_iomin_ge_065": 0.0,
            "mean_center_dist": 0.0,
            "frac_close_center_lt_015": 0.0,
        }
    ious, iomins = compute_iou_and_iomin_matrices(boxes, boxes)
    dists = compute_center_distance_matrix(boxes, boxes)
    iu, ju = np.triu_indices(n, k=1)
    p_iou = ious[iu, ju]
    p_iomin = iomins[iu, ju]
    p_dist = dists[iu, ju]
    return {
        "num_pairs": int(p_iou.size),
        "mean_pairwise_iou": float(np.mean(p_iou)),
        "frac_low_iou_lt_025": float(np.mean(p_iou < 0.25)),
        "mean_pairwise_iomin": float(np.mean(p_iomin)),
        "frac_high_iomin_ge_065": float(np.mean(p_iomin >= 0.65)),
        "mean_center_dist": float(np.mean(p_dist)),
        "frac_close_center_lt_015": float(np.mean(p_dist < 0.15)),
    }


def compute_phrase_budget_cannibalization(
    topk_phrase_ids: Sequence[int],
    positive_phrase_indices: Sequence[int],
    clean_topk_phrase_ids: Sequence[int],
) -> Dict[str, float]:
    """Đo mức chiếm dụng ngân sách Top-K query của negative phrases so với positive phrases."""
    pos_set = set(int(i) for i in positive_phrase_indices)
    clean_pos_frac = float(np.mean([1.0 if int(p) in pos_set else 0.0 for p in clean_topk_phrase_ids])) if clean_topk_phrase_ids else 0.0
    adv_pos_frac = float(np.mean([1.0 if int(p) in pos_set else 0.0 for p in topk_phrase_ids])) if topk_phrase_ids else 0.0
    return {
        "clean_positive_query_share": clean_pos_frac,
        "adv_positive_query_share": adv_pos_frac,
        "positive_share_drop": float(clean_pos_frac - adv_pos_frac),
    }
