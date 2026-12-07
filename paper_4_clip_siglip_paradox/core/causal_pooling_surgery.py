# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.causal_pooling_surgery
Mục đích: Phẫu thuật nhân quả 2x2 CHÍNH XÁC tại nút cổ chai Spatial-to-Global Pooling:
  - Nhân tố V (Patch Value Memory): nội dung biểu diễn patch tokens (clean vs. adv).
  - Nhân tố A (Pooling Attention Routing): trọng số định tuyến pooling (clean vs. adv).
Hỗ trợ 4 nhánh đối xứng:
  - 'clean'       : (V_clean, A_clean) — kiểm định tái tạo khớp < 1e-4 với forward() gốc.
  - 'memory_only' : (V_adv,   A_clean) — cô lập biến dạng giá trị patch khi giữ nguyên định tuyến sạch.
  - 'routing_only': (V_clean, A_adv)   — cô lập sai lệch định tuyến attention trên bộ nhớ sạch.
  - 'attack'      : (V_adv,   A_adv)   — tương tác đầy đủ V x A.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from paper_4_clip_siglip_paradox.core.adapters import VisionForwardComponents, VisionLanguageAdapter

POOLING_ARMS: Tuple[str, ...] = ("clean", "memory_only", "routing_only", "attack")


@torch.no_grad()
def run_swapped_pooling(
    adapter: VisionLanguageAdapter,
    comp_value: VisionForwardComponents,
    comp_routing: VisionForwardComponents,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Thực thi tầng pooling cuối cùng với:
      - Patch Value Memory lấy từ `comp_value.pre_pool_tokens`
      - Pooling Attention Routing (Key/Query) lấy từ `comp_routing.pre_pool_tokens`
    Trả về: (global_embed_L2 [B, D], pooling_attn_weights [B, H, N_keys]).
    """
    if not adapter.supports_pooling_surgery:
        raise ValueError(
            f"Họ mô hình '{adapter.family}' không có tầng attention pooling hỗ trợ hoán đổi V x A."
        )

    h_val = comp_value.pre_pool_tokens
    h_route = comp_routing.pre_pool_tokens

    if adapter.family == "clip":
        vm = adapter.model.vision_model
        last_layer = vm.encoder.layers[-1]
        attn_mod = last_layer.self_attn

        norm_r = last_layer.layer_norm1(h_route)
        norm_v = last_layer.layer_norm1(h_val)
        bsz, seq_len, dim = norm_v.shape
        n_heads = attn_mod.num_heads
        head_dim = attn_mod.head_dim

        # Tính trọng số attention từ token [CLS] (vị trí 0) của nguồn routing
        q_cls = attn_mod.q_proj(norm_r[:, :1, :]).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
        k_all = attn_mod.k_proj(norm_r).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        v_all = attn_mod.v_proj(norm_v).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)

        scores = torch.matmul(q_cls, k_all.transpose(-2, -1)) * (head_dim ** -0.5)
        probs = torch.softmax(scores, dim=-1)  # [B, H, 1, seq_len]
        attn_cls = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, 1, dim)
        attn_cls = attn_mod.out_proj(attn_cls)

        cls_after_attn = h_val[:, :1, :] + attn_cls
        cls_final = cls_after_attn + last_layer.mlp(last_layer.layer_norm2(cls_after_attn))
        pooled = vm.post_layernorm(cls_final[:, 0, :])
        proj = adapter.model.visual_projection(pooled)
        return F.normalize(proj.float(), p=2, dim=-1), probs[:, :, 0, :]

    if adapter.family in ("siglip", "siglip2"):
        head = adapter.model.vision_model.head
        bsz = h_val.shape[0]
        probe = head.probe.repeat(bsz, 1, 1)
        key_padding_mask = None
        if adapter.family == "siglip2" and "patch_mask" in comp_routing.extra:
            pm = comp_routing.extra["patch_mask"]
            kpm = ~(pm.bool())
            if kpm.any():
                key_padding_mask = kpm

        # PyTorch MultiheadAttention tách tường minh Key (routing) và Value (memory)
        pooled_attn, attn_weights = head.attention(
            query=probe,
            key=h_route,
            value=h_val,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        out_head = pooled_attn + head.mlp(head.layernorm(pooled_attn))
        embed = F.normalize(out_head[:, 0, :].float(), p=2, dim=-1)
        return embed, attn_weights[:, :, 0, :]

    raise ValueError(f"Chưa hỗ trợ causal pooling surgery cho họ '{adapter.family}'.")


@torch.no_grad()
def run_2x2_pooling_interventions(
    adapter: VisionLanguageAdapter,
    clean_image: torch.Tensor,
    adv_image: torch.Tensor,
    text_embeds: torch.Tensor,
    norm_mode: str = "native",
) -> Dict[str, Any]:
    """
    Chạy đầy đủ 4 nhánh phẫu thuật nhân quả 2x2 trên cặp (clean_image, adv_image)
    kèm kiểm tra sai số tái tạo tuyệt đối so với nhánh forward chuẩn.
    """
    comp_clean = adapter.extract_vision_components(clean_image, return_grad=False)
    comp_adv = adapter.extract_vision_components(adv_image, return_grad=False)

    arm_specs = {
        "clean": (comp_clean, comp_clean),
        "memory_only": (comp_adv, comp_clean),
        "routing_only": (comp_clean, comp_adv),
        "attack": (comp_adv, comp_adv),
    }

    arms_out: Dict[str, Dict[str, Any]] = {}
    for arm_name, (cv, cr) in arm_specs.items():
        emb, attn_w = run_swapped_pooling(adapter, comp_value=cv, comp_routing=cr)
        logits = adapter.compute_logits(emb, text_embeds)
        probs = adapter.score_concepts(logits, norm_mode=norm_mode)
        arms_out[arm_name] = {
            "embed": emb,
            "attn_weights": attn_w,
            "logits": logits,
            "probs": probs,
        }

    recon_err_clean = float(
        torch.max(torch.abs(arms_out["clean"]["embed"] - comp_clean.global_embed)).item()
    )
    recon_err_attack = float(
        torch.max(torch.abs(arms_out["attack"]["embed"] - comp_adv.global_embed)).item()
    )
    return {
        "arms": arms_out,
        "comp_clean": comp_clean,
        "comp_adv": comp_adv,
        "reconstruction_max_abs_err_clean": recon_err_clean,
        "reconstruction_max_abs_err_attack": recon_err_attack,
    }
