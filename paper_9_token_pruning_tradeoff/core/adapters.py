# -*- coding: utf-8 -*-
"""
Module: paper_9_token_pruning_tradeoff.core.adapters
Mục đích: Adapter thống nhất cho 3 họ Edge MLLM thực tế:
  - LLaVA-1.5 (`LlavaForConditionalGeneration`)
  - Qwen2-VL  (`Qwen2VLForConditionalGeneration` — hỗ trợ `mm_token_type_ids`)
  - PaliGemma (`PaliGemmaForConditionalGeneration`)
Cung cấp luồng `extract_visual_tokens` và `forward_llm_with_pruned_tokens` phục vụ cả
tấn công PGD lẫn Phẫu thuật nhân quả 2x2 (M_V x I_keep).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    CLIPVisionConfig,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
    PaliGemmaConfig,
    PaliGemmaForConditionalGeneration,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
)

from paper_9_token_pruning_tradeoff.core.token_pruners import (
    compute_token_saliency_scores,
    prune_visual_tokens,
)


class DeterministicEdgeTokenizer:
    YES_ID = 10
    NO_ID = 11

    def __init__(self, vocab_size: int = 120, max_length: int = 12) -> None:
        self.vocab_size = vocab_size
        self.max_length = max_length

    def encode_prompt(self, text: str, device: torch.device) -> torch.Tensor:
        words = [w for w in str(text).lower().replace("?", "").replace(":", "").split() if w][: self.max_length - 2]
        toks = [1]
        for w in words:
            if w == "yes":
                toks.append(self.YES_ID)
            elif w == "no":
                toks.append(self.NO_ID)
            else:
                h = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:8], 16)
                toks.append(12 + (h % (self.vocab_size - 24)))
        toks.append(2)
        return torch.tensor([toks], dtype=torch.long, device=device)


class EdgeMLLMAdapter:
    """Giao diện thống nhất cho LLaVA-1.5, Qwen2-VL và PaliGemma với Dynamic Token Pruning."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        family: str,
        model_id: str,
        model_tag: str,
        image_size: int,
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.family = family
        self.model_id = model_id
        self.model_tag = model_tag
        self.image_size = int(image_size)
        self.device = device
        self._mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        x = images_01.to(self.device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (x - self._mean) / self._std

    def extract_visual_tokens(self, images_01: torch.Tensor, return_grad: bool = False) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Trích xuất chuỗi visual tokens [1, N_vis, D_llm] đã chiếu sang không gian ngôn ngữ."""
        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        model_dtype = next(self.model.parameters()).dtype
        with ctx:
            pv = self.preprocess_images(images_01).to(dtype=model_dtype)
            if self.family in ("llava", "paligemma"):
                vis_feats = self.model.get_image_features(pv)
                if hasattr(vis_feats, "pooler_output") and vis_feats.pooler_output is not None:
                    vis_feats = vis_feats.pooler_output
                elif hasattr(vis_feats, "last_hidden_state"):
                    vis_feats = vis_feats.last_hidden_state
                if isinstance(vis_feats, (tuple, list)):
                    vis_feats = vis_feats[0]
                if vis_feats.ndim == 2:
                    vis_feats = vis_feats.unsqueeze(0)
            elif self.family == "qwen2_vl":
                # Lấy patch_size & temporal_patch_size động từ vision_config (14 cho Qwen2-VL-2B thật, 8 cho tiny-offline)
                vcfg = getattr(self.model.config, "vision_config", None)
                p = int(getattr(vcfg, "patch_size", 8))
                tp = int(getattr(vcfg, "temporal_patch_size", 2))
                sm = int(getattr(vcfg, "spatial_merge_size", 2))
                unit = p * sm
                if pv.shape[2] % unit != 0 or pv.shape[3] % unit != 0:
                    nh = max(unit, (pv.shape[2] // unit) * unit)
                    nw = max(unit, (pv.shape[3] // unit) * unit)
                    pv = F.interpolate(pv.float(), size=(nh, nw), mode="bilinear", align_corners=False).to(dtype=model_dtype)
                gh, gw = pv.shape[2] // p, pv.shape[3] // p
                pv_t = pv.unsqueeze(2).repeat(1, 1, tp, 1, 1)  # [1, 3, tp, H, W]
                patches = (
                    pv_t.reshape(1, 3, tp, gh, p, gw, p)
                    .permute(0, 3, 5, 1, 2, 4, 6)
                    .reshape(gh * gw, 3 * tp * p * p)
                )
                grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.long, device=self.device)
                vis_out = self.model.get_image_features(patches, image_grid_thw=grid_thw)
                if hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None:
                    vis_out = vis_out.pooler_output
                elif hasattr(vis_out, "last_hidden_state"):
                    vis_out = vis_out.last_hidden_state
                if isinstance(vis_out, (tuple, list)):
                    vis_out = torch.cat(vis_out, dim=0)
                vis_feats = vis_out.unsqueeze(0) if vis_out.ndim == 2 else vis_out
            else:
                raise ValueError(f"Họ Edge MLLM không hỗ trợ: {self.family}")

            vis_feats = vis_feats.float()
            n_vis = int(vis_feats.shape[1])
            g = max(1, int(round(math.sqrt(n_vis))))
            return vis_feats, (g, g)

    def forward_llm_with_pruned_tokens(
        self,
        pruned_visual_tokens: torch.Tensor,
        prompt_text: str,
        return_grad: bool = False,
    ) -> Dict[str, Any]:
        """Nối visual tokens đã cắt tỉa với prompt embeddings và suy luận trực tiếp qua LLM."""
        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        with ctx:
            if isinstance(self.tokenizer, DeterministicEdgeTokenizer):
                txt_ids = self.tokenizer.encode_prompt(prompt_text, self.device)
                yes_id, no_id = self.tokenizer.YES_ID, self.tokenizer.NO_ID
            else:
                enc = self.tokenizer(prompt_text, return_tensors="pt")
                txt_ids = enc["input_ids"].to(self.device)
                yes_id = int(self.tokenizer.encode("yes", add_special_tokens=False)[0])
                no_id = int(self.tokenizer.encode("no", add_special_tokens=False)[0])

            embed_layer = self.model.get_input_embeddings()
            txt_emb = embed_layer(txt_ids)
            inputs_embeds = torch.cat([pruned_visual_tokens.to(txt_emb.dtype), txt_emb], dim=1)
            attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=self.device)

            lm = self.model.language_model if hasattr(self.model, "language_model") else self.model.model.language_model
            lm_out = lm(inputs_embeds=inputs_embeds, attention_mask=attn_mask)
            hidden = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
            lm_head = self.model.lm_head if hasattr(self.model, "lm_head") else self.model.get_output_embeddings()
            logits = lm_head(hidden[:, -1, :])  # [1, V]
            pair = torch.stack([logits[0, no_id], logits[0, yes_id]], dim=0)
            probs = torch.softmax(pair.float(), dim=0)
            return {
                "yes_prob_tensor": probs[1],
                "yes_prob": float(probs[1].detach().item()),
                "pred_yes": int(probs[1].detach().item() >= 0.5),
            }


def run_2x2_token_pruning_surgery(
    adapter: EdgeMLLMAdapter,
    clean_image: torch.Tensor,
    adv_image: torch.Tensor,
    prompt_text: str,
    method: str = "fastv",
    prune_ratio: float = 0.75,
) -> Dict[str, Any]:
    """
    Phẫu thuật nhân quả 2x2 tại ranh giới Token Pruning:
      - Factor M_V (Visual Token Features) : clean vs. adv
      - Factor I_keep (Kept Token Mask)    : clean vs. adv
    """
    with torch.no_grad():
        v_clean, grid_hw = adapter.extract_visual_tokens(clean_image, return_grad=False)
        v_adv, _ = adapter.extract_visual_tokens(adv_image, return_grad=False)
        s_clean = compute_token_saliency_scores(v_clean)
        s_adv = compute_token_saliency_scores(v_adv)

        _, idx_clean = prune_visual_tokens(v_clean, s_clean, method=method, prune_ratio=prune_ratio)
        _, idx_adv = prune_visual_tokens(v_adv, s_adv, method=method, prune_ratio=prune_ratio)

        arms_tokens = {
            "clean": v_clean[:, idx_clean, :],
            "feature_only": v_adv[:, idx_clean, :],
            "eviction_only": v_clean[:, idx_adv, :],
            "attack": v_adv[:, idx_adv, :],
        }
        arms = {
            name: adapter.forward_llm_with_pruned_tokens(toks, prompt_text, return_grad=False)
            for name, toks in arms_tokens.items()
        }
        return {
            "arms": arms,
            "idx_clean": idx_clean,
            "idx_adv": idx_adv,
            "grid_hw": grid_hw,
        }


def build_tiny_offline_edge_mllm(model_id: str, model_tag: str, device: torch.device, image_size: int = 32) -> EdgeMLLMAdapter:
    low = model_id.lower()
    seed_int = int(hashlib.sha256(model_tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    rng = torch.random.get_rng_state()
    torch.manual_seed(seed_int)
    try:
        tok = DeterministicEdgeTokenizer(vocab_size=120, max_length=12)
        if "qwen" in low:
            cfg = Qwen2VLConfig(
                vision_config=dict(depth=1, embed_dim=32, mlp_ratio=2, num_heads=4, in_chans=3, hidden_size=32, patch_size=8, spatial_merge_size=2, temporal_patch_size=2),
                text_config=dict(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, rope_scaling={"type": "default", "mrope_section": [2, 1, 1]}),
                image_token_id=100, video_token_id=101, vision_start_token_id=102, vision_end_token_id=103,
            )
            return EdgeMLLMAdapter(Qwen2VLForConditionalGeneration(cfg), tok, "qwen2_vl", model_id, model_tag, image_size, device)
        if "paligemma" in low:
            cfg = PaliGemmaConfig(
                vision_config=dict(model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=image_size, patch_size=8, num_image_tokens=(image_size // 8) ** 2),
                text_config=dict(model_type="gemma", vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=8),
                image_token_index=100, projection_dim=32,
            )
            return EdgeMLLMAdapter(PaliGemmaForConditionalGeneration(cfg), tok, "paligemma", model_id, model_tag, image_size, device)
        l_vis = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=image_size, patch_size=8)
        l_txt = LlamaConfig(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)
        cfg = LlavaConfig(vision_config=l_vis, text_config=l_txt, image_token_index=100, vision_feature_select_strategy="default")
        return EdgeMLLMAdapter(LlavaForConditionalGeneration(cfg), tok, "llava", model_id, model_tag, image_size, device)
    finally:
        torch.random.set_rng_state(rng)


def load_pretrained_edge_mllm(
    model_id: str,
    model_tag: str,
    device: torch.device,
    image_size: int = 224,
) -> EdgeMLLMAdapter:
    """Nạp checkpoint thật từ HuggingFace với precision tối ưu VRAM (bf16 trên A100/L4, fp16 trên T4)."""
    import os

    low = model_id.lower()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if "qwen" in low:
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, token=hf_token)
        return EdgeMLLMAdapter(model, tok, "qwen2_vl", model_id, model_tag, max(224, image_size), device)
    if "paligemma" in low:
        model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, token=hf_token)
        img_sz = int(getattr(model.config.vision_config, "image_size", 224))
        return EdgeMLLMAdapter(model, tok, "paligemma", model_id, model_tag, img_sz, device)
    model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, token=hf_token)
    img_sz = int(getattr(model.config.vision_config, "image_size", 336))
    return EdgeMLLMAdapter(model, tok, "llava", model_id, model_tag, img_sz, device)
