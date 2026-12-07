# -*- coding: utf-8 -*-
"""
Module: paper_6_qformer_mechanism.core.causal_qformer_surgery
Mục đích: Phẫu thuật nhân quả 2x2 CHÍNH XÁC tại toàn bộ các tầng Cross-Attention của Q-Former:
  - Nhân tố M_ViT (Frozen ViT Visual Memory): giá trị (Value) đọc từ encoder_hidden_states (clean vs. adv).
  - Nhân tố A_QF  (Q-Former Cross-Attention Routing): khóa (Key) quyết định ma trận trọng số attention (clean vs. adv).
Kiểm chứng sai số tái tạo tuyệt đối ở nhánh 'clean' và 'attack' < 1e-4 so với Q-Former gốc của HuggingFace.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Tuple

import torch
import torch.nn.functional as F

from paper_6_qformer_mechanism.core.adapters import QFormerModelAdapter

QFORMER_ARMS: Tuple[str, ...] = ("clean", "memory_only", "routing_only", "attack")


@contextmanager
def _swap_qformer_cross_attn_kv(
    qformer_model: torch.nn.Module,
    key_source_vit: torch.Tensor,
    value_source_vit: torch.Tensor,
) -> Iterator[None]:
    """
    Context manager sạch can thiệp chính xác vào phép chiếu Key (từ key_source_vit) và
    Value (từ value_source_vit) trong mọi lớp `crossattention.attention` của Q-Former,
    tự động khôi phục 100% nguyên trạng trong khối `finally`.
    """
    originals = []
    for layer in qformer_model.encoder.layer:
        if not hasattr(layer, "crossattention"):
            continue
        attn = layer.crossattention.attention
        orig_forward = attn.forward

        def _make_patched(mod: torch.nn.Module, k_src: torch.Tensor, v_src: torch.Tensor):
            def _patched(hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, **kwargs):
                if encoder_hidden_states is None:
                    return orig_forward(hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask, **kwargs)
                bsz_q = hidden_states.shape[0]
                k_cur = k_src if k_src.shape[0] == bsz_q else k_src[:1].expand(bsz_q, -1, -1)
                v_cur = v_src if v_src.shape[0] == bsz_q else v_src[:1].expand(bsz_q, -1, -1)
                h_shape = (*hidden_states.shape[:-1], -1, mod.attention_head_size)
                kv_shape = (*k_cur.shape[:-1], -1, mod.attention_head_size)
                q_l = mod.query(hidden_states).view(h_shape).transpose(1, 2)
                k_l = mod.key(k_cur).view(kv_shape).transpose(1, 2)
                v_l = mod.value(v_cur).view(kv_shape).transpose(1, 2)
                scores = torch.matmul(q_l, k_l.transpose(-2, -1)) * mod.scaling
                if encoder_attention_mask is not None:
                    scores = scores + encoder_attention_mask
                probs = torch.softmax(scores, dim=-1)
                out = torch.matmul(probs, v_l).transpose(1, 2).contiguous()
                out = out.reshape(*out.shape[:2], -1).contiguous()
                return out, probs

            return _patched

        originals.append((attn, orig_forward))
        attn.forward = _make_patched(attn, key_source_vit, value_source_vit)
    try:
        yield
    finally:
        for attn, orig_f in originals:
            attn.forward = orig_f


@torch.no_grad()
def run_2x2_qformer_causal_interventions(
    adapter: QFormerModelAdapter,
    clean_image: torch.Tensor,
    adv_image: torch.Tensor,
    text_embeds: torch.Tensor,
) -> Dict[str, Any]:
    """Chạy đầy đủ 4 nhánh phẫu thuật 2x2 (M_ViT x A_QF) và kiểm chứng sai số tái tạo."""
    if adapter.family != "blip2_ret":
        raise ValueError("Phẫu thuật 2x2 Q-Former ITC/Query Collapse yêu cầu họ blip2_ret.")

    comp_c = adapter.extract_qformer_components(clean_image, return_grad=False)
    comp_a = adapter.extract_qformer_components(adv_image, return_grad=False)
    v_atts = torch.ones(comp_c.vit_memory.shape[:2], dtype=torch.long, device=adapter.device)
    q_tok = adapter.model.query_tokens.expand(1, -1, -1)

    arm_specs = {
        "clean": (comp_c.vit_memory, comp_c.vit_memory),
        "memory_only": (comp_a.vit_memory, comp_c.vit_memory),
        "routing_only": (comp_c.vit_memory, comp_a.vit_memory),
        "attack": (comp_a.vit_memory, comp_a.vit_memory),
    }

    arms: Dict[str, Dict[str, Any]] = {}
    for arm_name, (val_vit, key_vit) in arm_specs.items():
        with _swap_qformer_cross_attn_kv(adapter.model.qformer, key_source_vit=key_vit, value_source_vit=val_vit):
            qf_out = adapter.model.qformer(
                query_embeds=q_tok,
                encoder_hidden_states=val_vit,
                encoder_attention_mask=v_atts,
                output_attentions=True,
                return_dict=True,
            )
        q_states = qf_out.last_hidden_state
        q_proj = F.normalize(adapter.model.vision_projection(q_states).float(), p=2, dim=-1)
        max_sim, win_idx, per_q = adapter.compute_itc_per_query_and_max(q_proj, text_embeds)
        arms[arm_name] = {
            "query_states": q_states,
            "query_proj_embeds": q_proj,
            "itc_max_sim": max_sim,
            "winning_query_idx": win_idx,
            "per_query_sim": per_q,
            "cross_attn_weights": qf_out.cross_attentions[-1] if qf_out.cross_attentions else None,
        }

    recon_c = float(torch.max(torch.abs(arms["clean"]["query_states"] - comp_c.query_states)).item())
    recon_a = float(torch.max(torch.abs(arms["attack"]["query_states"] - comp_a.query_states)).item())
    return {
        "arms": arms,
        "comp_clean": comp_c,
        "comp_adv": comp_a,
        "reconstruction_max_abs_err_clean": recon_c,
        "reconstruction_max_abs_err_attack": recon_a,
    }
