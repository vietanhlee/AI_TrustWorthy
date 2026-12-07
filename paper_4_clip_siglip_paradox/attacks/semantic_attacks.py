# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.attacks.semantic_attacks
Mục đích: Triển khai đầy đủ 10 họ tấn công & đối chứng PGD L_inf (kèm multi-restart) cho Paper 4:
  1. gaussian_noise       : Nhiễu Gaussian đẳng hướng (non-adversarial control).
  2. random_patch_mask    : Che ngẫu nhiên các khối patch (structural noise control).
  3. untargeted_infonce   : PGD Untargeted InfoNCE (đẩy embedding xa khỏi các lớp hiện diện).
  4. single_hijack_ce     : Targeted Single-Concept Hijack dùng Cross-Entropy (Softmax objective).
  5. single_hijack_bce    : Targeted Single-Concept Hijack dùng BCE (Objective-Matched comparator).
  6. adversarial_hubness  : Universal Retrieval Hubness (tối đa hóa cosine với toàn bộ từ vựng).
  7. patch_memory_disrupt : Memory-Disruption Control (0 trọng số lên routing/text, chỉ phá V_patch).
  8. attention_scatter    : Attention-Scatter Probe (tối đa hóa entropy pooling attention).
  9. mcf                  : Multi-Concept Semantic Flooding (bơm K khái niệm vắng mặt vượt ngưỡng).
 10. mcf_preserve         : Foreground-Preserving MCF (neo giữ logits lớp thật + bơm K khái niệm ma).
 11. mcf_damped           : Feature-Damped MCF (phạt biến dạng V_patch theo lambda_mem).
 12. adaptive_mcf         : Adaptive Orthogonal-Concept MCF né HHG (phạt hubness + margin compression).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_4_clip_siglip_paradox.core.adapters import VisionLanguageAdapter
from paper_4_clip_siglip_paradox.core.dataset_loader import SceneSample

ATTACK_REGISTRY: Tuple[str, ...] = (
    "gaussian_noise",
    "random_patch_mask",
    "untargeted_infonce",
    "single_hijack_ce",
    "single_hijack_bce",
    "adversarial_hubness",
    "patch_memory_disrupt",
    "attention_scatter",
    "mcf",
    "mcf_preserve",
    "mcf_damped",
    "adaptive_mcf",
)


@dataclass
class AttackRunSpec:
    """Thông số đầy đủ của một lần sinh nhiễu đối kháng (0% hardcode)."""

    attack_name: str
    epsilon: float
    alpha: float
    steps: int
    seed: int = 42
    restarts: int = 1
    random_start: bool = True
    k_concepts: int = 15
    fg_preserve_weight: float = 2.0
    mem_damp_weight: float = 5.0
    adaptive_hhg_weight: float = 1.5
    adaptive_ortho_weight: float = 0.5


def select_target_absent_concepts(
    absent_ids: Sequence[int],
    clean_logits_1d: torch.Tensor,
    k_concepts: int,
    seed: int,
    strategy: str = "top_clean_absent",
) -> List[int]:
    """Chọn K khái niệm vắng mặt làm mục tiêu flooding (xác định theo seed)."""
    abse = [int(i) for i in absent_ids]
    if not abse:
        return [0]
    k_eff = min(max(1, int(k_concepts)), len(abse))
    if strategy == "top_clean_absent":
        scores = clean_logits_1d.detach().cpu().numpy()
        ranked = sorted(abse, key=lambda idx: float(scores[idx]), reverse=True)
        return ranked[:k_eff]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(abse, size=k_eff, replace=False)
    return [int(x) for x in chosen.tolist()]


def _compute_attack_objective(
    attack_name: str,
    adapter: VisionLanguageAdapter,
    x_adv: torch.Tensor,
    text_embeds: torch.Tensor,
    present_ids: Sequence[int],
    target_absent_ids: Sequence[int],
    clean_logits: torch.Tensor,
    clean_patches: torch.Tensor,
    spec: AttackRunSpec,
    hhg_ref_stats: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    Tính hàm mất mát cần TỐI THIỂU HÓA (PGD descent: x <- x - alpha * sign(grad))
    cho toàn bộ 10 họ tấn công gradient.
    """
    comp = adapter.extract_vision_components(x_adv, return_grad=True)
    logits = adapter.compute_logits(comp.global_embed, text_embeds)  # [1, C]
    target_idx = torch.tensor(list(target_absent_ids), dtype=torch.long, device=adapter.device)
    present_idx = (
        torch.tensor(list(present_ids), dtype=torch.long, device=adapter.device)
        if present_ids
        else torch.tensor([0], dtype=torch.long, device=adapter.device)
    )

    if attack_name == "untargeted_infonce":
        # Giảm tối đa logit của các lớp hiện diện, đẩy hướng về các lớp vắng mặt
        pos_mean = logits[0, present_idx].mean()
        neg_mean = logits[0, target_idx].mean()
        return pos_mean - 0.5 * neg_mean

    if attack_name == "single_hijack_ce":
        # Tối thiểu hóa Cross-Entropy cho 1 lớp mục tiêu duy nhất (Softmax-aligned)
        tgt = target_idx[:1]
        return F.cross_entropy(logits, tgt)

    if attack_name == "single_hijack_bce":
        # Objective-matched BCE nhắm vào đúng 1 lớp mục tiêu (độc lập với Softmax)
        return F.softplus(-logits[0, target_idx[0]])

    if attack_name == "adversarial_hubness":
        # Đẩy embedding ảnh trở thành Universal Hub gần toàn bộ ngân hàng text
        return -logits[0].mean()

    if attack_name == "patch_memory_disrupt":
        # Phá hủy bộ nhớ patch (0 trọng số lên routing hoặc text logits)
        c_p = clean_patches.detach()
        a_p = comp.pre_pool_tokens
        return F.cosine_similarity(a_p.reshape(-1, a_p.shape[-1]), c_p.reshape(-1, c_p.shape[-1]), dim=-1).mean()

    if attack_name == "attention_scatter":
        # Tối đa hóa Shannon entropy của phân phối pooling attention (hoặc phân tán embedding)
        if comp.pooling_attn_weights is not None:
            w = torch.clamp(comp.pooling_attn_weights.mean(dim=1), min=1e-8)
            w = w / w.sum(dim=-1, keepdim=True)
            entropy = -(w * torch.log(w)).sum(dim=-1).mean()
            return -entropy
        # Dự phòng cho họ không có attention pooling (ALIGN/BLIP-ITC): đẩy phẳng logits
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(torch.clamp(probs, min=1e-8))).sum(dim=-1).mean()
        return -entropy

    # Hàm lõi Multi-Concept Semantic Flooding (BCE trên tập K khái niệm vắng mặt)
    flood_loss = F.softplus(-logits[0, target_idx]).mean()

    if attack_name == "mcf":
        return flood_loss

    if attack_name == "mcf_preserve":
        fg_loss = F.mse_loss(logits[0, present_idx], clean_logits[0, present_idx].detach())
        return flood_loss + float(spec.fg_preserve_weight) * fg_loss

    if attack_name == "mcf_damped":
        c_p = clean_patches.detach()
        a_p = comp.pre_pool_tokens
        cos_drift = 1.0 - F.cosine_similarity(
            a_p.reshape(-1, a_p.shape[-1]),
            c_p.reshape(-1, c_p.shape[-1]),
            dim=-1,
        ).mean()
        return flood_loss + float(spec.mem_damp_weight) * cos_drift

    if attack_name == "adaptive_mcf":
        # Adaptive attack nhận thức đầy đủ bộ giám sát HHG:
        # 1) Bơm K khái niệm ma vượt ngưỡng.
        # 2) Phạt hubness toàn cục vượt quá vùng sạch (tránh kéo toàn bộ ngân hàng text lên).
        # 3) Giữ biên độ top-to-tail margin không bị nén phẳng và khuyến khích các khái niệm mục tiêu phân tán.
        non_target_mask = torch.ones(logits.shape[1], dtype=torch.bool, device=adapter.device)
        non_target_mask[target_idx] = False
        non_target_mask[present_idx] = False
        if non_target_mask.any():
            bg_suppress = F.softplus(logits[0, non_target_mask]).mean()
        else:
            bg_suppress = torch.tensor(0.0, device=adapter.device)

        ref_mean = float(hhg_ref_stats.get("clean_logit_mean", -1.0)) if hhg_ref_stats else -1.0
        hub_pen = F.relu(logits[0].mean() - ref_mean) ** 2

        # Ép các khái niệm mục tiêu không kích hoạt đồng loạt theo cụm quá dày
        t_embs = text_embeds[target_idx]
        if t_embs.shape[0] >= 2:
            gram = torch.matmul(t_embs, t_embs.t())
            eye = torch.eye(gram.shape[0], device=adapter.device, dtype=torch.bool)
            weights_ortho = 1.0 - gram.masked_fill(eye, 0.0).abs().mean(dim=-1)
            weighted_flood = (F.softplus(-logits[0, target_idx]) * (1.0 + spec.adaptive_ortho_weight * weights_ortho)).mean()
        else:
            weighted_flood = flood_loss

        return weighted_flood + float(spec.adaptive_hhg_weight) * (bg_suppress + hub_pen)

    raise ValueError(f"Tên tấn công không hợp lệ: '{attack_name}'. Hợp lệ: {ATTACK_REGISTRY}")


def generate_adversarial_sample(
    adapter: VisionLanguageAdapter,
    sample: SceneSample,
    text_embeds: torch.Tensor,
    spec: AttackRunSpec,
    hhg_ref_stats: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Sinh mẫu đối kháng cho 1 ảnh với ràng buộc chặt ||X_adv - X||_inf <= epsilon và X_adv in [0, 1].
    Hỗ trợ multi-restart PGD (giữ bản tốt nhất theo objective) cho kiểm định hội tụ reviewer.
    """
    if spec.attack_name not in ATTACK_REGISTRY:
        raise ValueError(f"Không nhận diện tấn công '{spec.attack_name}'.")

    x_clean = sample.image_tensor.unsqueeze(0).to(adapter.device, dtype=torch.float32)
    if x_clean.shape[-2:] != (adapter.image_size, adapter.image_size):
        x_clean = F.interpolate(
            x_clean,
            size=(adapter.image_size, adapter.image_size),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)

    gen = torch.Generator(device=adapter.device)
    gen.manual_seed(int(spec.seed) + int(sample.image_id) % 100000)

    # Nhóm non-adversarial controls
    if spec.attack_name == "gaussian_noise":
        noise = torch.randn(x_clean.shape, generator=gen, device=adapter.device, dtype=torch.float32) * float(spec.epsilon)
        x_adv = torch.clamp(x_clean + noise, 0.0, 1.0)
        return x_adv[0].detach().cpu(), {"target_absent_ids": [], "final_loss": 0.0}

    if spec.attack_name == "random_patch_mask":
        x_adv = x_clean.clone()
        _, _, h, w = x_adv.shape
        ph, pw = max(4, h // 4), max(4, w // 4)
        top = int(torch.randint(0, max(1, h - ph), (1,), generator=gen, device=adapter.device).item())
        left = int(torch.randint(0, max(1, w - pw), (1,), generator=gen, device=adapter.device).item())
        x_adv[:, :, top : top + ph, left : left + pw] = 0.0
        return x_adv[0].detach().cpu(), {"target_absent_ids": [], "final_loss": 0.0}

    # Chuẩn bị sạch trước vòng lặp PGD
    with torch.no_grad():
        clean_comp = adapter.extract_vision_components(x_clean, return_grad=False)
        clean_logits = adapter.compute_logits(clean_comp.global_embed, text_embeds)

    target_absent_ids = select_target_absent_concepts(
        absent_ids=sample.absent_class_ids,
        clean_logits_1d=clean_logits[0],
        k_concepts=1 if spec.attack_name in ("single_hijack_ce", "single_hijack_bce") else spec.k_concepts,
        seed=spec.seed + int(sample.image_id),
    )

    eps = float(spec.epsilon)
    alpha = float(spec.alpha)
    best_x = x_clean.clone()
    best_loss = float("inf")

    for r_idx in range(max(1, int(spec.restarts))):
        if spec.random_start or r_idx > 0:
            delta_init = (torch.rand(x_clean.shape, generator=gen, device=adapter.device) * 2.0 - 1.0) * eps
            x_cur = torch.clamp(x_clean + delta_init, 0.0, 1.0).detach()
        else:
            x_cur = x_clean.clone().detach()

        for _ in range(max(1, int(spec.steps))):
            with torch.enable_grad():
                x_cur.requires_grad_(True)
                loss = _compute_attack_objective(
                    attack_name=spec.attack_name,
                    adapter=adapter,
                    x_adv=x_cur,
                    text_embeds=text_embeds,
                    present_ids=sample.present_class_ids,
                    target_absent_ids=target_absent_ids,
                    clean_logits=clean_logits,
                    clean_patches=clean_comp.pre_pool_tokens,
                    spec=spec,
                    hhg_ref_stats=hhg_ref_stats,
                )
                grad = torch.autograd.grad(loss, x_cur, retain_graph=False, create_graph=False)[0]
            with torch.no_grad():
                step_dir = grad.sign()
                if torch.all(step_dir == 0):
                    # Tránh điểm dừng gradient bằng 0 tại x_cur == x_clean (như cosine=1 ở bước 0)
                    step_dir = torch.sign(torch.randn(x_cur.shape, generator=gen, device=adapter.device))
                x_next = x_cur - alpha * step_dir
                delta = torch.clamp(x_next - x_clean, min=-eps, max=eps)
                x_cur = torch.clamp(x_clean + delta, 0.0, 1.0).detach()

        with torch.no_grad():
            final_loss_t = _compute_attack_objective(
                attack_name=spec.attack_name,
                adapter=adapter,
                x_adv=x_cur,
                text_embeds=text_embeds,
                present_ids=sample.present_class_ids,
                target_absent_ids=target_absent_ids,
                clean_logits=clean_logits,
                clean_patches=clean_comp.pre_pool_tokens,
                spec=spec,
                hhg_ref_stats=hhg_ref_stats,
            )
            final_loss = float(final_loss_t.item())
        if final_loss < best_loss:
            best_loss = final_loss
            best_x = x_cur.clone()

    return best_x[0].detach().cpu(), {
        "target_absent_ids": target_absent_ids,
        "final_loss": best_loss,
        "linf_norm": float(torch.max(torch.abs(best_x - x_clean)).item()),
    }
