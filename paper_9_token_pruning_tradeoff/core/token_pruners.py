# -*- coding: utf-8 -*-
"""
Module: paper_9_token_pruning_tradeoff.core.token_pruners
Mục đích: Triển khai thống nhất 5 chế độ Dynamic Visual Token Pruning trên [1, N_vis, D]:
  1. full_token : Giữ 100% visual tokens (0% pruning).
  2. random     : Chọn ngẫu nhiên K tokens (uninformed baseline).
  3. fastv      : Chọn Top-K tokens theo điểm saliency / attention lớp nông.
  4. visionzip  : Chọn Top-(K-1) dominant tokens + gộp trung bình các background tokens thành 1 token.
  5. prumerge   : Chọn outlier tokens vượt ngưỡng phân vị + gộp lân cận theo độ tương đồng cosine.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

PRUNING_METHODS: Tuple[str, ...] = ("full_token", "random", "fastv", "visionzip", "prumerge")


def compute_token_saliency_scores(visual_tokens: torch.Tensor) -> torch.Tensor:
    """
    Tính điểm saliency chuẩn hóa [B, N_vis] dựa trên chuẩn L2 kết hợp độ lệch so với mean token
    (tương thích differentiable cho PGD Adversarial Token Eviction).
    """
    mean_tok = visual_tokens.mean(dim=1, keepdim=True)
    diff_norm = torch.norm(visual_tokens - mean_tok, p=2, dim=-1)
    l2_norm = torch.norm(visual_tokens, p=2, dim=-1)
    return 0.5 * diff_norm + 0.5 * l2_norm


def prune_visual_tokens(
    visual_tokens: torch.Tensor,
    saliency_scores: torch.Tensor,
    method: str = "fastv",
    prune_ratio: float = 0.75,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Thực thi cắt tỉa visual tokens [1, N_vis, D] -> (pruned_tokens [1, K, D], kept_indices [K]).
    """
    if method not in PRUNING_METHODS:
        raise ValueError(f"Phương pháp pruning không hợp lệ: '{method}'.")
    n_vis = int(visual_tokens.shape[1])
    if method == "full_token" or prune_ratio <= 0.0:
        idx = torch.arange(n_vis, device=visual_tokens.device, dtype=torch.long)
        return visual_tokens, idx

    k_keep = max(1, min(n_vis, int(round(n_vis * (1.0 - float(prune_ratio))))))
    scores = saliency_scores[0]

    if method == "random":
        gen = torch.Generator(device=visual_tokens.device).manual_seed(seed)
        perm = torch.randperm(n_vis, generator=gen, device=visual_tokens.device)
        keep_idx = torch.sort(perm[:k_keep]).values
        return visual_tokens[:, keep_idx, :], keep_idx

    if method == "fastv":
        _, topk = torch.topk(scores, k=k_keep, dim=-1)
        keep_idx = torch.sort(topk).values
        return visual_tokens[:, keep_idx, :], keep_idx

    if method == "visionzip":
        if k_keep == 1:
            top1 = torch.argmax(scores).unsqueeze(0)
            return visual_tokens[:, top1, :], top1
        k_dom = k_keep - 1
        _, dom_idx = torch.topk(scores, k=k_dom, dim=-1)
        dom_idx = torch.sort(dom_idx).values
        mask_bg = torch.ones(n_vis, dtype=torch.bool, device=visual_tokens.device)
        mask_bg[dom_idx] = False
        bg_tokens = visual_tokens[:, mask_bg, :]
        merged_bg = bg_tokens.mean(dim=1, keepdim=True) if bg_tokens.shape[1] > 0 else visual_tokens[:, :1, :]
        return torch.cat([visual_tokens[:, dom_idx, :], merged_bg], dim=1), dom_idx

    # prumerge: chọn Top-K outlier tokens + gộp có trọng số các token lân cận có cosine cao
    _, dom_idx = torch.topk(scores, k=k_keep, dim=-1)
    dom_idx = torch.sort(dom_idx).values
    dom_toks = visual_tokens[0, dom_idx, :]  # [K, D]
    all_norm = F.normalize(visual_tokens[0], p=2, dim=-1)
    dom_norm = F.normalize(dom_toks, p=2, dim=-1)
    assign = torch.argmax(torch.matmul(all_norm, dom_norm.t()), dim=-1)  # [N_vis]
    merged = []
    for slot in range(k_keep):
        members = visual_tokens[0, assign == slot, :]
        merged.append(members.mean(dim=0) if members.shape[0] > 0 else dom_toks[slot])
    return torch.stack(merged, dim=0).unsqueeze(0), dom_idx


def compute_gt_token_eviction_rate(
    kept_indices: torch.Tensor,
    grid_hw: Tuple[int, int],
    gt_boxes_xyxy: np.ndarray,
) -> float:
    """
    Đo Selective Blindness: tỷ lệ visual tokens nằm bên trong GT object boxes bị đá văng khỏi kept_indices.
    """
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    gt = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if gt.shape[0] == 0 or gh <= 0 or gw <= 0:
        return 0.0
    kept_set = set(int(i) for i in kept_indices.detach().cpu().tolist())
    gt_indices = []
    for r in range(gh):
        cy = (r + 0.5) / float(gh)
        for c in range(gw):
            cx = (c + 0.5) / float(gw)
            if any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in gt):
                gt_indices.append(r * gw + c)
    if not gt_indices:
        return 0.0
    evicted = sum(1 for gi in gt_indices if gi not in kept_set)
    return float(evicted / len(gt_indices))
