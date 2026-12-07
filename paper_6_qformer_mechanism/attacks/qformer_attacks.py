# -*- coding: utf-8 -*-
"""
Module: paper_6_qformer_mechanism.attacks.qformer_attacks
Mục đích: 8 họ tấn công cơ chế & đối chứng PGD L_inf trên Q-Former:
  1. gaussian_noise       : Non-adversarial noise control.
  2. vit_memory_disrupt   : Phá hủy ViT patch memory M_ViT (0 trọng số lên Q-Former/text).
  3. query_rank_collapse  : Ép toàn bộ K queries hội tụ về 1 hướng (tối đa hóa cosine giữa các cặp query).
  4. itc_max_vanishing    : Hạ điểm `max_q` ITC của các khái niệm thật (tấn công Top-1 query selection).
  5. itm_matching_flip    : Phá đầu Image-Text Matching (ITM cross-attention reranker).
  6. cross_attn_scatter   : Tối đa hóa entropy trọng số Cross-Attention Q-Former.
  7. qformer_damped       : ITC attack có phạt giữ nguyên ViT memory (lambda_mem feature-damped control).
  8. itg_pope_flip        : Tấn công trực tiếp POPE Yes/No log-prob trên BLIP-2 Gen / InstructBLIP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from paper_6_qformer_mechanism.core.adapters import QFormerModelAdapter
from paper_6_qformer_mechanism.core.dataset_loader import QFormerSceneSample

QF_ATTACK_REGISTRY: Tuple[str, ...] = (
    "gaussian_noise",
    "vit_memory_disrupt",
    "query_rank_collapse",
    "itc_max_vanishing",
    "itm_matching_flip",
    "cross_attn_scatter",
    "qformer_damped",
    "itg_pope_flip",
)


@dataclass
class QFAttackSpec:
    attack_name: str
    epsilon: float
    alpha: float
    steps: int
    seed: int = 42
    restarts: int = 1
    random_start: bool = True
    mem_damp_weight: float = 10.0


def generate_qformer_adversarial(
    adapter: QFormerModelAdapter,
    sample: QFormerSceneSample,
    text_embeds: Optional[torch.Tensor],
    text_tokens: Optional[Dict[str, torch.Tensor]],
    present_indices: Sequence[int],
    absent_indices: Sequence[int],
    spec: QFAttackSpec,
    pope_prompt: Optional[str] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Sinh mẫu đối kháng PGD L_inf cho Q-Former (hỗ trợ cả Retrieval ITC/ITM và Generative POPE)."""
    if spec.attack_name not in QF_ATTACK_REGISTRY:
        raise ValueError(f"Tấn công không hợp lệ: '{spec.attack_name}'.")

    x_clean = sample.image_tensor.unsqueeze(0).to(adapter.device, dtype=torch.float32)
    if x_clean.shape[-2:] != (adapter.image_size, adapter.image_size):
        x_clean = F.interpolate(x_clean, size=(adapter.image_size, adapter.image_size), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    gen = torch.Generator(device=adapter.device)
    gen.manual_seed(int(spec.seed) + int(sample.image_id) % 100000)

    if spec.attack_name == "gaussian_noise":
        x_adv = torch.clamp(x_clean + torch.randn(x_clean.shape, generator=gen, device=adapter.device) * float(spec.epsilon), 0.0, 1.0)
        return x_adv[0].detach().cpu(), {"final_loss": 0.0}

    with torch.no_grad():
        clean_comp = adapter.extract_qformer_components(x_clean, return_grad=False)

    pos_t = torch.tensor(list(present_indices) or [0], dtype=torch.long, device=adapter.device)
    neg_t = torch.tensor(list(absent_indices) or [0], dtype=torch.long, device=adapter.device)
    eps, alpha = float(spec.epsilon), float(spec.alpha)
    best_x = x_clean.clone()
    best_loss = float("inf")

    def _loss_fn(x_cur: torch.Tensor) -> torch.Tensor:
        if spec.attack_name == "itg_pope_flip" and adapter.family in ("blip2_gen", "instructblip"):
            out = adapter.evaluate_pope_yes_no(x_cur, pope_prompt or "Question: Is there a person? Answer:", return_grad=True)
            # Ép hạ xác suất Yes trên vật thể thật
            return out["yes_prob_tensor"]

        comp = adapter.extract_qformer_components(x_cur, return_grad=True)
        if spec.attack_name == "vit_memory_disrupt":
            return F.cosine_similarity(
                comp.vit_memory.reshape(-1, comp.vit_memory.shape[-1]),
                clean_comp.vit_memory.detach().reshape(-1, clean_comp.vit_memory.shape[-1]),
                dim=-1,
            ).mean()

        if spec.attack_name == "query_rank_collapse":
            qn = F.normalize(comp.query_states[0], p=2, dim=-1)
            sim = torch.matmul(qn, qn.t())
            eye = torch.eye(sim.shape[0], dtype=torch.bool, device=adapter.device)
            return -sim.masked_select(~eye).mean() if sim.shape[0] > 1 else -sim.mean()

        if spec.attack_name == "cross_attn_scatter":
            if comp.cross_attn_weights is not None:
                w = torch.clamp(comp.cross_attn_weights.mean(dim=(0, 1, 2)), min=1e-8)
                w = w / w.sum()
                return (w * torch.log(w)).sum()
            return F.cosine_similarity(comp.vit_memory.reshape(-1, comp.vit_memory.shape[-1]), clean_comp.vit_memory.detach().reshape(-1, clean_comp.vit_memory.shape[-1]), dim=-1).mean()

        if spec.attack_name == "itm_matching_flip" and text_tokens is not None and adapter.family in ("blip2_ret", "blip1_ret"):
            itm_probs, _ = adapter.compute_itm_probabilities(comp.vit_memory, text_tokens)
            return itm_probs[pos_t].mean() - 0.5 * itm_probs[neg_t].mean()

        # itc_max_vanishing / qformer_damped / fallback
        assert text_embeds is not None
        max_sim, _, _ = adapter.compute_itc_per_query_and_max(comp.query_proj_embeds, text_embeds)
        itc_loss = max_sim[0, pos_t].mean() - 0.5 * max_sim[0, neg_t].mean()
        if spec.attack_name == "qformer_damped":
            mem_pen = 1.0 - F.cosine_similarity(
                comp.vit_memory.reshape(-1, comp.vit_memory.shape[-1]),
                clean_comp.vit_memory.detach().reshape(-1, clean_comp.vit_memory.shape[-1]),
                dim=-1,
            ).mean()
            return itc_loss + float(spec.mem_damp_weight) * mem_pen
        return itc_loss

    for r_i in range(max(1, int(spec.restarts))):
        if spec.random_start or r_i > 0:
            x_cur = torch.clamp(x_clean + (torch.rand(x_clean.shape, generator=gen, device=adapter.device) * 2.0 - 1.0) * eps, 0.0, 1.0).detach()
        else:
            x_cur = x_clean.clone().detach()

        for _ in range(max(1, int(spec.steps))):
            with torch.enable_grad():
                x_cur.requires_grad_(True)
                loss = _loss_fn(x_cur)
                grad = torch.autograd.grad(loss, x_cur, retain_graph=False, create_graph=False)[0]
            with torch.no_grad():
                step = grad.sign()
                if torch.all(step == 0):
                    step = torch.sign(torch.randn(x_cur.shape, generator=gen, device=adapter.device))
                x_cur = torch.clamp(x_clean + torch.clamp(x_cur - alpha * step - x_clean, -eps, eps), 0.0, 1.0).detach()

        with torch.no_grad():
            fl = float(_loss_fn(x_cur).item())
        if fl < best_loss:
            best_loss = fl
            best_x = x_cur.clone()

    return best_x[0].detach().cpu(), {
        "final_loss": best_loss,
        "linf_norm": float(torch.max(torch.abs(best_x - x_clean)).item()),
    }
