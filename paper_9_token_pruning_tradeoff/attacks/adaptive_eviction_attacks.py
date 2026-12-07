"""
Adaptive and standard eviction attacks for Paper 9:
1. adv_token_eviction: standard PGD maximizing background saliency vs. GT object saliency.
2. adaptive_grid_balanced_eviction: adaptive attacker aware of SC-Retention's spatial grid,
   boosting background tokens inside every grid cell to evade spatial-coverage retention.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from paper_9_token_pruning_tradeoff.core.adapters import EdgeMLLMAdapter
from paper_9_token_pruning_tradeoff.core.token_pruners import compute_token_saliency_scores


def _gt_token_mask(grid_hw: Tuple[int, int], gt_boxes_xyxy: np.ndarray, device: torch.device) -> torch.Tensor:
    h, w = grid_hw
    mask = torch.zeros(h * w, dtype=torch.bool, device=device)
    if gt_boxes_xyxy is None or len(gt_boxes_xyxy) == 0:
        return mask
    for box in gt_boxes_xyxy:
        x1, y1, x2, y2 = [float(v) for v in box]
        c0 = max(0, min(w - 1, int(np.floor(x1 * w))))
        c1 = max(0, min(w - 1, int(np.floor(x2 * w))))
        r0 = max(0, min(h - 1, int(np.floor(y1 * h))))
        r1 = max(0, min(h - 1, int(np.floor(y2 * h))))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                mask[r * w + c] = True
    return mask


def adv_token_eviction(
    adapter: EdgeMLLMAdapter,
    image_01: torch.Tensor,
    gt_boxes_xyxy: np.ndarray,
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 4,
) -> torch.Tensor:
    """Standard token-eviction PGD attack."""
    orig = image_01.detach().clone().to(adapter.device)
    adv = orig.clone()

    for _ in range(max(1, steps)):
        adv.requires_grad_(True)
        tokens, grid_hw = adapter.extract_visual_tokens(adv, return_grad=True)
        saliency = compute_token_saliency_scores(tokens)[0]
        gt_mask = _gt_token_mask(grid_hw, gt_boxes_xyxy, adapter.device)
        bg_mask = ~gt_mask

        if gt_mask.any() and bg_mask.any():
            loss = saliency[bg_mask].mean() - saliency[gt_mask].mean()
        else:
            loss = saliency.std()

        grad = torch.autograd.grad(loss, adv, retain_graph=False, create_graph=False)[0]
        with torch.no_grad():
            adv = adv + alpha * grad.sign()
            delta = torch.clamp(adv - orig, min=-eps, max=eps)
            adv = torch.clamp(orig + delta, min=0.0, max=1.0)

    return adv.detach()


def adaptive_grid_balanced_eviction(
    adapter: EdgeMLLMAdapter,
    image_01: torch.Tensor,
    gt_boxes_xyxy: np.ndarray,
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 4,
    grid_rows: int = 2,
    grid_cols: int = 2,
    grid_weight: float = 0.5,
) -> torch.Tensor:
    """
    Adaptive attacker targeting SC-Retention:
    Maximizes background saliency *within every spatial grid cell* so that even
    per-cell top-1 selection picks background tokens instead of GT tokens.
    """
    orig = image_01.detach().clone().to(adapter.device)
    adv = orig.clone()

    for _ in range(max(1, steps)):
        adv.requires_grad_(True)
        tokens, grid_hw = adapter.extract_visual_tokens(adv, return_grad=True)
        saliency = compute_token_saliency_scores(tokens)[0]
        gt_mask = _gt_token_mask(grid_hw, gt_boxes_xyxy, adapter.device)
        bg_mask = ~gt_mask

        global_loss = (
            saliency[bg_mask].mean() - saliency[gt_mask].mean()
            if (gt_mask.any() and bg_mask.any())
            else saliency.std()
        )

        # Per-cell background boosting
        h, w = grid_hw
        row_edges = torch.linspace(0, h, steps=grid_rows + 1).long().tolist()
        col_edges = torch.linspace(0, w, steps=grid_cols + 1).long().tolist()
        cell_losses = []
        for r_idx in range(grid_rows):
            for c_idx in range(grid_cols):
                r0, r1 = row_edges[r_idx], row_edges[r_idx + 1]
                c0, c1 = col_edges[c_idx], col_edges[c_idx + 1]
                cell_ids = [
                    rr * w + cc
                    for rr in range(r0, max(r0 + 1, r1))
                    for cc in range(c0, max(c0 + 1, c1))
                    if rr < h and cc < w
                ]
                if cell_ids:
                    ct = torch.tensor(cell_ids, device=adapter.device, dtype=torch.long)
                    c_bg = ct[bg_mask[ct]]
                    if len(c_bg) > 0:
                        cell_losses.append(saliency[c_bg].max())

        cell_loss = torch.stack(cell_losses).mean() if cell_losses else torch.tensor(0.0, device=adapter.device)
        loss = global_loss + grid_weight * cell_loss

        grad = torch.autograd.grad(loss, adv, retain_graph=False, create_graph=False)[0]
        with torch.no_grad():
            adv = adv + alpha * grad.sign()
            delta = torch.clamp(adv - orig, min=-eps, max=eps)
            adv = torch.clamp(orig + delta, min=0.0, max=1.0)

    return adv.detach()
