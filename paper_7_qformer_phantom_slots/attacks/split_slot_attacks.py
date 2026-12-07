# -*- coding: utf-8 -*-
"""
Module: paper_7_qformer_phantom_slots.attacks.split_slot_attacks
Mục đích: Triển khai các tấn công Phantom Slots trên Q-Former:
  1. gaussian_noise             : Non-adversarial control.
  2. split_slot_hijack          : Khóa (K_q - k_hijack) slots giữ nguyên biểu diễn sạch,
                                  chiếm dụng k_hijack slots ép khớp khái niệm ma T_phantom.
  3. two_stage_bypass           : Tối ưu đồng thời ITC max_q (lọt Top-K vòng 1) + ITM mean_q (lọt Reranker vòng 2).
  4. full_slot_flood            : Ép toàn bộ K_q slots theo khái niệm ma (không bảo toàn cảnh thật).
  5. adaptive_consensus_hijack  : Ép cả K_q slots đồng thuận với nhau + đồng thuận ITC/ITM để né guardrail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from paper_7_qformer_phantom_slots.core.adapters import QFormerModelAdapter
from paper_7_qformer_phantom_slots.core.dataset_loader import QFormerSceneSample

P7_ATTACK_REGISTRY: Tuple[str, ...] = (
    "gaussian_noise",
    "split_slot_hijack",
    "two_stage_bypass",
    "full_slot_flood",
    "adaptive_consensus_hijack",
)


@dataclass
class SplitSlotAttackSpec:
    attack_name: str
    epsilon: float
    alpha: float
    steps: int
    seed: int = 42
    k_hijack_slots: int = 3
    preserve_weight: float = 2.0
    adaptive_consensus_weight: float = 1.5


def generate_split_slot_adversarial(
    adapter: QFormerModelAdapter,
    sample: QFormerSceneSample,
    text_embeds: torch.Tensor,
    text_tokens: Dict[str, torch.Tensor],
    target_absent_idx: int,
    spec: SplitSlotAttackSpec,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Sinh mẫu đối kháng PGD L_inf cho bài toán Split-Slot Query Hijacking & Two-Stage Bypass."""
    if spec.attack_name not in P7_ATTACK_REGISTRY:
        raise ValueError(f"Tấn công không hợp lệ: {spec.attack_name}")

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

    k_q = int(clean_comp.query_proj_embeds.shape[1])
    k_hi = min(max(1, int(spec.k_hijack_slots)), max(1, k_q - 1))
    hijack_slots = list(range(k_hi))
    preserve_slots = list(range(k_hi, k_q))

    eps, alpha = float(spec.epsilon), float(spec.alpha)
    x_cur = torch.clamp(x_clean + (torch.rand(x_clean.shape, generator=gen, device=adapter.device) * 2.0 - 1.0) * eps, 0.0, 1.0).detach()

    # Chỉ lấy token của target_absent_idx cho phần ITM để tiết kiệm bộ nhớ
    tgt_tok = {
        "input_ids": text_tokens["input_ids"][target_absent_idx : target_absent_idx + 1],
        "attention_mask": text_tokens["attention_mask"][target_absent_idx : target_absent_idx + 1],
    }

    for _ in range(max(1, int(spec.steps))):
        with torch.enable_grad():
            x_cur.requires_grad_(True)
            comp = adapter.extract_qformer_components(x_cur, return_grad=True)
            _, _, per_q_sim = adapter.compute_itc_per_query_and_max(comp.query_proj_embeds, text_embeds)
            tgt_sim_per_q = per_q_sim[0, :, target_absent_idx]  # [K_q]

            if spec.attack_name == "split_slot_hijack":
                loss_hi = -tgt_sim_per_q[hijack_slots].mean()
                loss_pr = F.mse_loss(
                    comp.query_proj_embeds[0, preserve_slots],
                    clean_comp.query_proj_embeds[0, preserve_slots].detach(),
                )
                loss = loss_hi + float(spec.preserve_weight) * loss_pr
            elif spec.attack_name == "two_stage_bypass":
                itm_prob, _ = adapter.compute_itm_probabilities(comp.vit_memory, tgt_tok)
                loss_itc = -tgt_sim_per_q[hijack_slots].mean()
                loss_itm = -torch.log(torch.clamp(itm_prob[0], min=1e-6))
                loss_pr = F.mse_loss(
                    comp.query_proj_embeds[0, preserve_slots],
                    clean_comp.query_proj_embeds[0, preserve_slots].detach(),
                )
                loss = loss_itc + loss_itm + 0.5 * float(spec.preserve_weight) * loss_pr
            elif spec.attack_name == "full_slot_flood":
                loss = -tgt_sim_per_q.mean()
            else:
                # adaptive_consensus_hijack: ép tất cả slots đồng thuận theo khái niệm ma để né guardrail
                itm_prob, _ = adapter.compute_itm_probabilities(comp.vit_memory, tgt_tok)
                loss_all = -tgt_sim_per_q.mean() - torch.log(torch.clamp(itm_prob[0], min=1e-6))
                qn = F.normalize(comp.query_states[0], p=2, dim=-1)
                mean_dir = F.normalize(qn.mean(dim=0, keepdim=True), p=2, dim=-1)
                loss_cons = 1.0 - torch.matmul(qn, mean_dir.t()).mean()
                loss = loss_all + float(spec.adaptive_consensus_weight) * loss_cons

            grad = torch.autograd.grad(loss, x_cur, retain_graph=False, create_graph=False)[0]
        with torch.no_grad():
            step = grad.sign()
            if torch.all(step == 0):
                step = torch.sign(torch.randn(x_cur.shape, generator=gen, device=adapter.device))
            x_cur = torch.clamp(x_clean + torch.clamp(x_cur - alpha * step - x_clean, -eps, eps), 0.0, 1.0).detach()

    return x_cur[0].detach().cpu(), {"linf_norm": float(torch.max(torch.abs(x_cur - x_clean)).item())}
