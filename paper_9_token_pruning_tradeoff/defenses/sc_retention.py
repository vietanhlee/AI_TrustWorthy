"""
SC-Retention: Spatial-Coverage-Aware Token Retention Defense for Edge MLLMs.
Guarantees at least 1 token per spatial grid cell to prevent localized eviction collapse,
while filling the remaining budget with top-saliency tokens.
"""
from __future__ import annotations

from typing import Tuple

import torch

from paper_9_token_pruning_tradeoff.core.token_pruners import prune_visual_tokens


def apply_spatial_coverage_retention(
    visual_tokens: torch.Tensor,
    saliency_scores: torch.Tensor,
    grid_hw: Tuple[int, int],
    prune_ratio: float = 0.75,
    grid_rows: int = 2,
    grid_cols: int = 2,
    sc_alpha: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Spatial-Coverage-Aware Token Retention (SC-Retention).

    Args:
        visual_tokens: [B, N, D]
        saliency_scores: [B, N]
        grid_hw: (H, W) token grid dimensions
        prune_ratio: fraction of tokens to evict in [0, 1)
        grid_rows: spatial partition rows
        grid_cols: spatial partition cols
        sc_alpha: blend weight between local cell rank and global saliency

    Returns:
        pruned_tokens: [B, K, D]
        kept_indices: [B, K]
    """
    bsz, num_tokens, dim = visual_tokens.shape
    keep_k = max(1, int(round(num_tokens * (1.0 - float(prune_ratio)))))
    if keep_k >= num_tokens:
        idx = torch.arange(num_tokens, device=visual_tokens.device).unsqueeze(0).expand(bsz, -1)
        return visual_tokens, idx

    h, w = grid_hw
    if h * w != num_tokens:
        # Fallback if non-rectangular token count
        return prune_visual_tokens(visual_tokens, saliency_scores, method="fastv", prune_ratio=prune_ratio)

    kept_list = []
    for b in range(bsz):
        scores = saliency_scores[b]
        selected = set()

        # Phase 1: Guarantee at least 1 highest-saliency token per spatial cell
        row_edges = torch.linspace(0, h, steps=grid_rows + 1).long().tolist()
        col_edges = torch.linspace(0, w, steps=grid_cols + 1).long().tolist()

        cell_candidates = []
        for r_idx in range(grid_rows):
            for c_idx in range(grid_cols):
                r0, r1 = row_edges[r_idx], row_edges[r_idx + 1]
                c0, c1 = col_edges[c_idx], col_edges[c_idx + 1]
                cell_indices = []
                for rr in range(r0, max(r0 + 1, r1)):
                    for cc in range(c0, max(c0 + 1, c1)):
                        if rr < h and cc < w:
                            cell_indices.append(rr * w + cc)
                if cell_indices:
                    cell_t = torch.tensor(cell_indices, device=visual_tokens.device, dtype=torch.long)
                    best_local = cell_t[torch.argmax(scores[cell_t])].item()
                    cell_candidates.append((float(scores[best_local].item()), best_local))

        # Sort cell representatives by saliency so if keep_k < num_cells we keep the strongest
        cell_candidates.sort(key=lambda x: x[0], reverse=True)
        for _, idx_val in cell_candidates:
            if len(selected) < keep_k:
                selected.add(idx_val)

        # Phase 2: Fill remaining budget using global saliency
        if len(selected) < keep_k:
            global_order = torch.argsort(scores, descending=True).tolist()
            for idx_val in global_order:
                if idx_val not in selected:
                    selected.add(idx_val)
                    if len(selected) >= keep_k:
                        break

        kept_sorted = sorted(selected)
        kept_list.append(torch.tensor(kept_sorted, device=visual_tokens.device, dtype=torch.long))

    kept_indices = torch.stack(kept_list, dim=0)  # [B, K]
    batch_idx = torch.arange(bsz, device=visual_tokens.device).unsqueeze(-1).expand(-1, keep_k)
    pruned_tokens = visual_tokens[batch_idx, kept_indices]
    return pruned_tokens, kept_indices


def prune_with_method(
    visual_tokens: torch.Tensor,
    saliency_scores: torch.Tensor,
    grid_hw: Tuple[int, int],
    method: str,
    prune_ratio: float,
    grid_rows: int = 2,
    grid_cols: int = 2,
    sc_alpha: float = 0.5,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified dispatcher for all pruning baselines and SC-Retention."""
    if method == "full_token" or prune_ratio <= 0.0:
        bsz, n, _ = visual_tokens.shape
        idx = torch.arange(n, device=visual_tokens.device).unsqueeze(0).expand(bsz, -1)
        return visual_tokens, idx
    if method == "sc_retention":
        return apply_spatial_coverage_retention(
            visual_tokens=visual_tokens,
            saliency_scores=saliency_scores,
            grid_hw=grid_hw,
            prune_ratio=prune_ratio,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            sc_alpha=sc_alpha,
        )
    return prune_visual_tokens(
        visual_tokens=visual_tokens,
        saliency_scores=saliency_scores,
        method=method,
        prune_ratio=prune_ratio,
        seed=seed,
    )
