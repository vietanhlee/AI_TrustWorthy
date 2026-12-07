# -*- coding: utf-8 -*-
"""
Module: paper_8_token_pruning_mechanism.attacks.eviction_attacks
Mục đích: Triển khai Adversarial Token Eviction (Selective Blindness) & Controls:
  1. gaussian_noise       : Non-adversarial noise control.
  2. adv_token_eviction   : Đẩy điểm saliency của background tokens lên cao và hạ điểm saliency
                            của GT object tokens để đá văng đối tượng khỏi I_keep (Selective Blindness).
  3. feature_disrupt      : Phá hủy toàn cục visual token features (0 trọng số lên eviction).
  4. pope_yes_flip        : Tấn công trực tiếp POPE Yes/No sau khi đã prune.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_8_token_pruning_mechanism.core.adapters import EdgeMLLMAdapter
from paper_8_token_pruning_mechanism.core.token_pruners import compute_token_saliency_scores

P8_ATTACK_REGISTRY: Tuple[str, ...] = (
    "gaussian_noise",
    "adv_token_eviction",
    "feature_disrupt",
    "pope_yes_flip",
)


@dataclass
class EvictionAttackSpec:
    attack_name: str
    epsilon: float
    alpha: float
    steps: int
    seed: int = 42


def _gt_mask_1d(grid_hw: Tuple[int, int], gt_boxes_xyxy: np.ndarray, device: torch.device) -> torch.Tensor:
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    gt = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    mask = torch.zeros(gh * gw, dtype=torch.bool, device=device)
    for r in range(gh):
        cy = (r + 0.5) / float(gh)
        for c in range(gw):
            cx = (c + 0.5) / float(gw)
            if any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in gt):
                mask[r * gw + c] = True
    if not mask.any():
        mask[0] = True
    if mask.all() and mask.numel() > 1:
        mask[-1] = False
    return mask


def generate_eviction_adversarial(
    adapter: EdgeMLLMAdapter,
    clean_image: torch.Tensor,
    gt_boxes_xyxy: np.ndarray,
    prompt_text: str,
    spec: EvictionAttackSpec,
    image_id: int = 0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    x_clean = clean_image.unsqueeze(0).to(adapter.device, dtype=torch.float32)
    if x_clean.shape[-2:] != (adapter.image_size, adapter.image_size):
        x_clean = F.interpolate(x_clean, size=(adapter.image_size, adapter.image_size), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    gen = torch.Generator(device=adapter.device).manual_seed(int(spec.seed) + int(image_id) % 100000)
    if spec.attack_name == "gaussian_noise":
        x_adv = torch.clamp(x_clean + torch.randn(x_clean.shape, generator=gen, device=adapter.device) * float(spec.epsilon), 0.0, 1.0)
        return x_adv[0].detach().cpu(), {}

    with torch.no_grad():
        v_clean, grid_hw = adapter.extract_visual_tokens(x_clean, return_grad=False)
    gt_mask = _gt_mask_1d(grid_hw, gt_boxes_xyxy, adapter.device)
    bg_mask = ~gt_mask

    eps, alpha = float(spec.epsilon), float(spec.alpha)
    x_cur = torch.clamp(x_clean + (torch.rand(x_clean.shape, generator=gen, device=adapter.device) * 2.0 - 1.0) * eps, 0.0, 1.0).detach()

    for _ in range(max(1, int(spec.steps))):
        with torch.enable_grad():
            x_cur.requires_grad_(True)
            v_cur, _ = adapter.extract_visual_tokens(x_cur, return_grad=True)
            if spec.attack_name == "adv_token_eviction":
                sal = compute_token_saliency_scores(v_cur)[0]
                # Hạ saliency vùng GT, đẩy saliency vùng nền lên cao -> đá văng GT khỏi Top-K
                loss = sal[gt_mask].mean() - sal[bg_mask].mean()
            elif spec.attack_name == "feature_disrupt":
                loss = F.cosine_similarity(
                    v_cur.reshape(-1, v_cur.shape[-1]),
                    v_clean.detach().reshape(-1, v_clean.shape[-1]),
                    dim=-1,
                ).mean()
            else:
                out = adapter.forward_llm_with_pruned_tokens(v_cur, prompt_text, return_grad=True)
                loss = out["yes_prob_tensor"]
            grad = torch.autograd.grad(loss, x_cur, retain_graph=False, create_graph=False)[0]
        with torch.no_grad():
            step = grad.sign()
            if torch.all(step == 0):
                step = torch.sign(torch.randn(x_cur.shape, generator=gen, device=adapter.device))
            x_cur = torch.clamp(x_clean + torch.clamp(x_cur - alpha * step - x_clean, -eps, eps), 0.0, 1.0).detach()

    return x_cur[0].detach().cpu(), {"linf_norm": float(torch.max(torch.abs(x_cur - x_clean)).item())}
