# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.adapters
Mục đích: Lớp thích ứng thống nhất (Unified Model Adapters) cho 5 họ Vision-Language Encoders
trên `transformers`:
  1. CLIP (ViT + Softmax InfoNCE + [CLS] pooling)
  2. SigLIP (ViT + Pairwise Sigmoid + MAP Attention Pooling)
  3. SigLIP 2 (ViT + Sigmoid/Caption/Distill + MAP Attention Pooling, hỗ trợ differentiable patchify)
  4. ALIGN (EfficientNet CNN + Softmax + Global Average Pooling)
  5. BLIP (ViT + Dual-Encoder ITC và Cross-Attention ITM Reranker)

Hỗ trợ hai chế độ nạp minh bạch:
  - Production (`tiny_offline=False`): nạp trực tiếp HuggingFace pretrained checkpoint & processor.
  - Offline Verification (`tiny_offline=True`): khởi tạo đúng lớp `transformers` thực với cấu hình tiny
    xác định (không tải weights từ mạng) để kiểm định toàn bộ pipeline và gradient flow trên CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AlignConfig,
    AlignModel,
    AutoModel,
    AutoProcessor,
    BlipConfig,
    BlipForImageTextRetrieval,
    CLIPConfig,
    CLIPModel,
    Siglip2Config,
    Siglip2Model,
    SiglipConfig,
    SiglipModel,
)


@dataclass
class VisionForwardComponents:
    """Thành phần trung gian tại nút cổ chai Spatial-to-Global Pooling cho 1 batch ảnh."""

    pre_pool_tokens: torch.Tensor              # [B, N_tokens, D] ngay trước tầng pooling cuối
    pooling_attn_weights: Optional[torch.Tensor]  # [B, H, N_keys] trọng số attention pooling (nếu có)
    global_embed: torch.Tensor                 # [B, D_proj] embedding đã chuẩn hóa L2
    grid_hw: Tuple[int, int]                   # Kích thước lưới không gian (H_p, W_p)
    has_cls_token: bool                        # True cho CLIP/BLIP, False cho SigLIP/SigLIP2/ALIGN
    extra: Dict[str, Any]


class DeterministicHashTokenizer:
    """Tokenizer băm xác định dùng riêng cho chế độ kiểm thử offline (tiny_offline=True)."""

    def __init__(self, vocab_size: int = 100, max_length: int = 12) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.max_length = max(4, int(max_length))

    def __call__(
        self,
        texts: Sequence[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        ids_list: List[List[int]] = []
        masks_list: List[List[int]] = []
        for text in texts:
            words = [w for w in str(text).lower().split() if w][: self.max_length - 2]
            toks = [1]
            for w in words:
                h = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:8], 16)
                toks.append(3 + (h % (self.vocab_size - 4)))
            toks.append(2)
            mask = [1] * len(toks)
            while len(toks) < self.max_length:
                toks.append(0)
                mask.append(0)
            ids_list.append(toks[: self.max_length])
            masks_list.append(mask[: self.max_length])
        return {
            "input_ids": torch.tensor(ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(masks_list, dtype=torch.long),
        }


class VisionLanguageAdapter:
    """Giao diện chuẩn thống nhất cho mọi họ Dual-Encoder & Retrieval VLM trong Paper 4."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        family: str,
        model_id: str,
        model_tag: str,
        image_size: int,
        image_mean: Tuple[float, float, float],
        image_std: Tuple[float, float, float],
        device: torch.device,
        native_norm_mode: str,
        supports_pooling_surgery: bool,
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
        self.native_norm_mode = native_norm_mode
        self.supports_pooling_surgery = supports_pooling_surgery
        self._mean = torch.tensor(image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        """Chuẩn hóa differentiable từ [B, 3, H, W] trong [0, 1] về độ phân giải và mean/std chuẩn."""
        x = images_01.to(self.device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return (x - self._mean) / self._std

    def _patchify_for_siglip2(
        self,
        normed_images: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chuyển đổi differentiable [B, 3, H, W] -> patchified tensor cho Siglip2VisionModel."""
        bsz, ch, h, w = normed_images.shape
        patch_size = int(self.model.config.vision_config.patch_size)
        gh, gw = h // patch_size, w // patch_size
        # [B, C, gh, P, gw, P] -> [B, gh*gw, C*P*P]
        patches = (
            normed_images[:, :, : gh * patch_size, : gw * patch_size]
            .reshape(bsz, ch, gh, patch_size, gw, patch_size)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(bsz, gh * gw, patch_size * patch_size * ch)
        )
        max_patches = int(self.model.config.vision_config.num_patches)
        n_valid = patches.shape[1]
        if n_valid < max_patches:
            pad = torch.zeros(
                (bsz, max_patches - n_valid, patches.shape[-1]),
                dtype=patches.dtype,
                device=patches.device,
            )
            patches = torch.cat([patches, pad], dim=1)
            mask = torch.zeros((bsz, max_patches), dtype=torch.long, device=patches.device)
            mask[:, :n_valid] = 1
        else:
            patches = patches[:, :max_patches, :]
            mask = torch.ones((bsz, max_patches), dtype=torch.long, device=patches.device)
        spatial_shapes = torch.tensor([[gh, gw]] * bsz, dtype=torch.long, device=patches.device)
        return patches, mask, spatial_shapes

    def tokenize_prompts(self, prompts: Sequence[str]) -> Dict[str, torch.Tensor]:
        """Tokenize danh sách câu nhắc văn bản trên thiết bị thực thi."""
        kwargs: Dict[str, Any] = {"return_tensors": "pt", "padding": True, "truncation": True}
        if self.family in ("siglip", "siglip2") and not isinstance(self.tokenizer, DeterministicHashTokenizer):
            kwargs["padding"] = "max_length"
        enc = self.tokenizer(list(prompts), **kwargs)
        return {k: v.to(self.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Mã hóa toàn bộ văn bản khái niệm thành embedding chuẩn hóa L2 [C, D]."""
        toks = self.tokenize_prompts(prompts)
        input_ids = toks["input_ids"]
        attn_mask = toks.get("attention_mask", torch.ones_like(input_ids))

        if self.family == "clip":
            txt_out = self.model.text_model(input_ids=input_ids, attention_mask=attn_mask)
            feats = self.model.text_projection(txt_out.pooler_output)
        elif self.family in ("siglip", "siglip2"):
            txt_out = self.model.text_model(input_ids=input_ids, attention_mask=attn_mask)
            feats = txt_out.pooler_output
        elif self.family == "align":
            txt_out = self.model.text_model(input_ids=input_ids, attention_mask=attn_mask)
            feats = self.model.text_projection(txt_out.pooler_output)
        elif self.family == "blip":
            txt_out = self.model.text_encoder(input_ids=input_ids, attention_mask=attn_mask)
            feats = self.model.text_proj(txt_out.last_hidden_state[:, 0, :])
        else:
            raise ValueError(f"Họ mô hình không hỗ trợ: {self.family}")

        feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats, toks

    def extract_vision_components(
        self,
        images_01: torch.Tensor,
        return_grad: bool = False,
    ) -> VisionForwardComponents:
        """
        Trích xuất sạch (pre_pool_tokens, pooling_attn_weights, global_embed, grid_hw)
        phục vụ cả tấn công differentiable lẫn phẫu thuật nhân quả 2x2.
        """
        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        with ctx:
            normed = self.preprocess_images(images_01)
            if self.family == "clip":
                return self._forward_clip_vision(normed)
            if self.family == "siglip":
                return self._forward_siglip_vision(normed)
            if self.family == "siglip2":
                return self._forward_siglip2_vision(normed)
            if self.family == "align":
                return self._forward_align_vision(normed)
            if self.family == "blip":
                return self._forward_blip_vision(normed)
            raise ValueError(f"Họ mô hình không hỗ trợ: {self.family}")

    def _forward_clip_vision(self, normed: torch.Tensor) -> VisionForwardComponents:
        vm = self.model.vision_model
        hidden = vm.embeddings(normed)
        hidden = vm.pre_layrnorm(hidden)
        layers = vm.encoder.layers
        # Chạy toàn bộ tầng 0 .. L-2 để lấy đúng pre_pool_tokens đi vào lớp cuối cùng
        for layer in layers[:-1]:
            hidden = layer(hidden, attention_mask=None)
        pre_pool_tokens = hidden

        # Chạy tường minh lớp cuối để lấy chính xác trọng số attention từ [CLS] -> các patch
        last_layer = layers[-1]
        normed_h = last_layer.layer_norm1(pre_pool_tokens)
        attn_mod = last_layer.self_attn
        bsz, seq_len, dim = normed_h.shape
        n_heads = attn_mod.num_heads
        head_dim = attn_mod.head_dim

        q = attn_mod.q_proj(normed_h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        k = attn_mod.k_proj(normed_h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        v = attn_mod.v_proj(normed_h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        scale = head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        attn_out = attn_mod.out_proj(attn_out)

        h_after_attn = pre_pool_tokens + attn_out
        h_final = h_after_attn + last_layer.mlp(last_layer.layer_norm2(h_after_attn))
        pooled = vm.post_layernorm(h_final[:, 0, :])
        proj = self.model.visual_projection(pooled)
        global_embed = F.normalize(proj.float(), p=2, dim=-1)

        n_patches = seq_len - 1
        g = int(round(math.sqrt(n_patches)))
        cls_attn = probs[:, :, 0, :]  # [B, H, 1 + N_p]
        return VisionForwardComponents(
            pre_pool_tokens=pre_pool_tokens,
            pooling_attn_weights=cls_attn,
            global_embed=global_embed,
            grid_hw=(g, g),
            has_cls_token=True,
            extra={"post_final_tokens": h_final},
        )

    def _forward_siglip_vision(self, normed: torch.Tensor) -> VisionForwardComponents:
        vm = self.model.vision_model
        hidden = vm.embeddings(normed)
        enc_out = vm.encoder(inputs_embeds=hidden)
        pre_pool_tokens = vm.post_layernorm(enc_out.last_hidden_state)

        head = vm.head
        bsz = pre_pool_tokens.shape[0]
        probe = head.probe.repeat(bsz, 1, 1)
        pooled_attn, attn_weights = head.attention(
            probe,
            pre_pool_tokens,
            pre_pool_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        res = pooled_attn
        out_head = res + head.mlp(head.layernorm(pooled_attn))
        global_embed = F.normalize(out_head[:, 0, :].float(), p=2, dim=-1)

        n_patches = pre_pool_tokens.shape[1]
        g = int(round(math.sqrt(n_patches)))
        return VisionForwardComponents(
            pre_pool_tokens=pre_pool_tokens,
            pooling_attn_weights=attn_weights[:, :, 0, :],  # [B, H, N_p]
            global_embed=global_embed,
            grid_hw=(g, g),
            has_cls_token=False,
            extra={},
        )

    def _forward_siglip2_vision(self, normed: torch.Tensor) -> VisionForwardComponents:
        vm = self.model.vision_model
        patches, patch_mask, spatial_shapes = self._patchify_for_siglip2(normed)
        hidden = vm.embeddings(patches, spatial_shapes)
        enc_out = vm.encoder(inputs_embeds=hidden)
        pre_pool_tokens = vm.post_layernorm(enc_out.last_hidden_state)

        head = vm.head
        bsz = pre_pool_tokens.shape[0]
        probe = head.probe.repeat(bsz, 1, 1)
        key_padding_mask = ~(patch_mask.bool())
        pooled_attn, attn_weights = head.attention(
            probe,
            pre_pool_tokens,
            pre_pool_tokens,
            key_padding_mask=key_padding_mask if key_padding_mask.any() else None,
            need_weights=True,
            average_attn_weights=False,
        )
        res = pooled_attn
        out_head = res + head.mlp(head.layernorm(pooled_attn))
        global_embed = F.normalize(out_head[:, 0, :].float(), p=2, dim=-1)

        gh, gw = int(spatial_shapes[0, 0].item()), int(spatial_shapes[0, 1].item())
        return VisionForwardComponents(
            pre_pool_tokens=pre_pool_tokens,
            pooling_attn_weights=attn_weights[:, :, 0, : gh * gw],
            global_embed=global_embed,
            grid_hw=(gh, gw),
            has_cls_token=False,
            extra={"patch_mask": patch_mask, "spatial_shapes": spatial_shapes},
        )

    def _forward_align_vision(self, normed: torch.Tensor) -> VisionForwardComponents:
        vis_out = self.model.vision_model(pixel_values=normed)
        feat_map = vis_out.last_hidden_state  # [B, C, H', W']
        bsz, ch, gh, gw = feat_map.shape
        tokens = feat_map.flatten(2).transpose(1, 2)  # [B, H'*W', C]
        pooled = vis_out.pooler_output
        global_embed = F.normalize(pooled.float(), p=2, dim=-1)
        # Global Average Pooling có trọng số đồng đều 1/(H'*W')
        uniform_attn = torch.full((bsz, 1, gh * gw), 1.0 / float(max(1, gh * gw)), device=normed.device)
        return VisionForwardComponents(
            pre_pool_tokens=tokens,
            pooling_attn_weights=uniform_attn,
            global_embed=global_embed,
            grid_hw=(gh, gw),
            has_cls_token=False,
            extra={},
        )

    def _forward_blip_vision(self, normed: torch.Tensor) -> VisionForwardComponents:
        vis_out = self.model.vision_model(pixel_values=normed)
        tokens = vis_out.last_hidden_state  # [B, 1 + N_p, D]
        proj = self.model.vision_proj(tokens[:, 0, :])
        global_embed = F.normalize(proj.float(), p=2, dim=-1)
        n_patches = tokens.shape[1] - 1
        g = int(round(math.sqrt(n_patches)))
        return VisionForwardComponents(
            pre_pool_tokens=tokens,
            pooling_attn_weights=None,
            global_embed=global_embed,
            grid_hw=(g, g),
            has_cls_token=True,
            extra={"vision_embeds_full": tokens},
        )

    def get_logit_scale_and_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trả về (scale, bias) nguyên bản của từng họ mô hình."""
        zero = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        if self.family == "clip":
            return self.model.logit_scale.exp().float(), zero
        if self.family in ("siglip", "siglip2"):
            return self.model.logit_scale.exp().float(), self.model.logit_bias.float()
        if self.family == "align":
            temp = torch.clamp(self.model.temperature.float().abs(), min=1e-4)
            return 1.0 / temp, zero
        if self.family == "blip":
            return torch.tensor(10.0, device=self.device, dtype=torch.float32), zero
        return torch.tensor(1.0, device=self.device, dtype=torch.float32), zero

    def compute_logits(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Tính ma trận logit tương đồng ảnh-văn bản [B, C] với đúng scale/bias gốc."""
        scale, bias = self.get_logit_scale_and_bias()
        cos_sim = torch.matmul(image_embeds.float(), text_embeds.float().t())
        return cos_sim * scale + bias

    def compute_blip_itm_probs(
        self,
        vision_embeds_full: torch.Tensor,
        text_tokens: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Tính điểm xác suất khớp cặp Cross-Attention ITM của BLIP (so sánh ITC vs. ITM)."""
        if self.family != "blip":
            raise RuntimeError("compute_blip_itm_probs chỉ áp dụng cho họ BLIP.")
        bsz = vision_embeds_full.shape[0]
        num_concepts = text_tokens["input_ids"].shape[0]
        input_ids = text_tokens["input_ids"]
        attn_mask = text_tokens.get("attention_mask", torch.ones_like(input_ids))
        probs_rows: List[torch.Tensor] = []
        for i in range(bsz):
            v_exp = vision_embeds_full[i : i + 1].expand(num_concepts, -1, -1)
            v_mask = torch.ones(v_exp.shape[:2], dtype=torch.long, device=self.device)
            out = self.model.text_encoder(
                input_ids=input_ids,
                attention_mask=attn_mask,
                encoder_hidden_states=v_exp,
                encoder_attention_mask=v_mask,
            )
            itm_logits = self.model.itm_head(out.last_hidden_state[:, 0, :])
            probs_rows.append(torch.softmax(itm_logits, dim=-1)[:, 1])
        return torch.stack(probs_rows, dim=0)

    def score_concepts(
        self,
        logits: torch.Tensor,
        norm_mode: str = "native",
        temperature: float = 1.0,
        bias_shift: float = 0.0,
    ) -> torch.Tensor:
        """
        Chuyển đổi logits [B, C] -> xác suất [B, C] theo chế độ chuẩn hóa (hỗ trợ ma trận 2x2):
          - 'native': Softmax cho CLIP/ALIGN/BLIP-ITC; Pairwise Sigmoid cho SigLIP/SigLIP 2.
          - 'softmax': Ép chuẩn hóa cạnh tranh Softmax (tổng bằng 1).
          - 'sigmoid': Ép chuẩn hóa độc lập Sigmoid (bỏ cạnh tranh xác suất).
        """
        mode = self.native_norm_mode if norm_mode == "native" else norm_mode
        scaled = (logits.float() + float(bias_shift)) / max(1e-4, float(temperature))
        if mode == "softmax":
            return torch.softmax(scaled, dim=-1)
        if mode == "sigmoid":
            return torch.sigmoid(scaled)
        raise ValueError(f"Chế độ chuẩn hóa không hợp lệ: {mode}")


def calibrate_sigmoid_bias_for_target_fpr(
    cal_logits: np.ndarray,
    cal_absent_sets: Sequence[Sequence[int]],
    target_fpr: float = 0.05,
    activation_threshold: float = 0.50,
) -> Dict[str, float]:
    """
    Hiệu chuẩn `bias_shift` hoàn toàn trên calibration pool sạch (N_cal) sao cho khi áp dụng
    `sigmoid(logits + bias_shift) >= activation_threshold`, tỷ lệ kích hoạt giả trên tập khái niệm
    vắng mặt sạch khớp chính xác `target_fpr`.
    Mục đích khoa học:
      - Loại bỏ hoàn toàn bẫy CLIP pretrained thật (nơi logit_bias=0, logit ~ +25 -> sigmoid=1.0).
      - Loại bỏ phản biện algebraic tautology khi so sánh CLIP vs. SigLIP dưới cùng chế độ suy luận
        đa nhãn FPR-matched.
    """
    logits = np.asarray(cal_logits, dtype=np.float64)
    absent_vals: List[float] = []
    for i, abs_ids in enumerate(cal_absent_sets):
        if i >= logits.shape[0]:
            break
        for c in abs_ids:
            if 0 <= int(c) < logits.shape[1] and np.isfinite(logits[i, int(c)]):
                absent_vals.append(float(logits[i, int(c)]))

    tau = float(np.clip(activation_threshold, 1e-5, 1.0 - 1e-5))
    tau_logit = math.log(tau / (1.0 - tau))
    if not absent_vals:
        return {
            "bias_shift": 0.0,
            "absent_quantile_logit": 0.0,
            "clean_cal_absent_fpr": 0.0,
            "target_fpr": float(target_fpr),
        }

    arr = np.asarray(absent_vals, dtype=np.float64)
    q_level = float(np.clip(1.0 - float(target_fpr), 0.5, 0.9999))
    q_logit = float(np.quantile(arr, q_level))
    bias_shift = float(tau_logit - q_logit)
    shifted_probs = 1.0 / (1.0 + np.exp(-np.clip(arr + bias_shift, -40.0, 40.0)))
    achieved_fpr = float(np.mean(shifted_probs >= tau))
    return {
        "bias_shift": bias_shift,
        "absent_quantile_logit": q_logit,
        "clean_cal_absent_fpr": achieved_fpr,
        "target_fpr": float(target_fpr),
    }


def _infer_family(model_id: str) -> str:
    low = model_id.lower()
    if "siglip2" in low:
        return "siglip2"
    if "siglip" in low:
        return "siglip"
    if "align" in low:
        return "align"
    if "blip" in low:
        return "blip"
    return "clip"


def build_tiny_offline_adapter(
    model_alias: str,
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    image_size: int = 32,
) -> VisionLanguageAdapter:
    """
    Khởi tạo adapter với đúng lớp `transformers` thật (kích thước tiny, trọng số cố định theo seed)
    để chạy kiểm thử toàn bộ logic offline trên CPU mà không tải weights từ internet.
    """
    family = _infer_family(resolved_id)
    seed_int = int(hashlib.sha256(model_tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed_int)
    try:
        tok = DeterministicHashTokenizer(vocab_size=100, max_length=12)
        if family == "clip":
            cfg = CLIPConfig(
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    max_position_embeddings=16,
                    bos_token_id=1,
                    eos_token_id=2,
                ),
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=image_size,
                    patch_size=8,
                ),
                projection_dim=16,
            )
            model = CLIPModel(cfg)
            return VisionLanguageAdapter(
                model=model,
                tokenizer=tok,
                family="clip",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=image_size,
                image_mean=(0.48145466, 0.4578275, 0.40821073),
                image_std=(0.26862954, 0.26130258, 0.27577711),
                device=device,
                native_norm_mode="softmax",
                supports_pooling_surgery=True,
            )

        if family == "siglip":
            cfg = SiglipConfig(
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    max_position_embeddings=16,
                ),
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=image_size,
                    patch_size=8,
                ),
            )
            model = SiglipModel(cfg)
            with torch.no_grad():
                model.logit_scale.fill_(math.log(10.0))
                model.logit_bias.fill_(-1.5)
            return VisionLanguageAdapter(
                model=model,
                tokenizer=tok,
                family="siglip",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=image_size,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
                device=device,
                native_norm_mode="sigmoid",
                supports_pooling_surgery=True,
            )

        if family == "siglip2":
            patch_size = 8
            n_patches = (image_size // patch_size) ** 2
            cfg = Siglip2Config(
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    max_position_embeddings=16,
                ),
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    patch_size=patch_size,
                    num_patches=n_patches,
                ),
            )
            model = Siglip2Model(cfg)
            with torch.no_grad():
                model.logit_scale.fill_(math.log(10.0))
                model.logit_bias.fill_(-1.5)
            return VisionLanguageAdapter(
                model=model,
                tokenizer=tok,
                family="siglip2",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=image_size,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
                device=device,
                native_norm_mode="sigmoid",
                supports_pooling_surgery=True,
            )

        if family == "align":
            align_img = max(32, image_size)
            cfg = AlignConfig(
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=64,
                ),
                vision_config=dict(
                    num_channels=3,
                    image_size=align_img,
                    hidden_dim=32,
                    kernel_sizes=[3],
                    expand_ratios=[1],
                    in_channels=[32],
                    out_channels=[32],
                    strides=[2],
                    num_block_repeats=[1],
                    width_coefficient=1.0,
                    depth_coefficient=1.0,
                ),
                projection_dim=32,
            )
            model = AlignModel(cfg)
            return VisionLanguageAdapter(
                model=model,
                tokenizer=tok,
                family="align",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=align_img,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
                device=device,
                native_norm_mode="softmax",
                supports_pooling_surgery=False,
            )

        if family == "blip":
            cfg = BlipConfig(
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=64,
                    encoder_hidden_size=32,
                ),
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=image_size,
                    patch_size=8,
                ),
                projection_dim=16,
            )
            model = BlipForImageTextRetrieval(cfg)
            return VisionLanguageAdapter(
                model=model,
                tokenizer=tok,
                family="blip",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=image_size,
                image_mean=(0.48145466, 0.4578275, 0.40821073),
                image_std=(0.26862954, 0.26130258, 0.27577711),
                device=device,
                native_norm_mode="softmax",
                supports_pooling_surgery=False,
            )
        raise ValueError(f"Không nhận diện được họ mô hình cho alias '{model_alias}' ({resolved_id}).")
    finally:
        torch.random.set_rng_state(gen_state)


def load_vlm_adapter(
    model_alias_or_id: str,
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    tiny_offline: bool = False,
    tiny_image_size: int = 32,
) -> VisionLanguageAdapter:
    """Nạp adapter theo chế độ Production (HuggingFace) hoặc Tiny Offline."""
    if tiny_offline:
        return build_tiny_offline_adapter(
            model_alias=model_alias_or_id,
            resolved_id=resolved_id,
            model_tag=model_tag,
            device=device,
            image_size=tiny_image_size,
        )

    family = _infer_family(resolved_id)
    processor = AutoProcessor.from_pretrained(resolved_id)
    if family == "blip":
        model = BlipForImageTextRetrieval.from_pretrained(resolved_id)
    else:
        model = AutoModel.from_pretrained(resolved_id)

    img_proc = getattr(processor, "image_processor", processor)
    mean = tuple(getattr(img_proc, "image_mean", (0.5, 0.5, 0.5)))
    std = tuple(getattr(img_proc, "image_std", (0.5, 0.5, 0.5)))
    size_cfg = getattr(img_proc, "size", 224)
    if isinstance(size_cfg, dict):
        img_size = int(size_cfg.get("height") or size_cfg.get("shortest_edge") or 224)
    else:
        img_size = int(size_cfg)
    tokenizer = getattr(processor, "tokenizer", processor)
    native_norm = "sigmoid" if family in ("siglip", "siglip2") else "softmax"
    supports_surgery = family in ("clip", "siglip", "siglip2")
    return VisionLanguageAdapter(
        model=model,
        tokenizer=tokenizer,
        family=family,
        model_id=resolved_id,
        model_tag=model_tag,
        image_size=img_size,
        image_mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        image_std=(float(std[0]), float(std[1]), float(std[2])),
        device=device,
        native_norm_mode=native_norm,
        supports_pooling_surgery=supports_surgery,
    )
