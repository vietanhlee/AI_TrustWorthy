# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.adapters
Mục đích: Lớp thích ứng thống nhất cho 4 paradigm phát hiện đối tượng trong Paper 5:
  1. Grounding DINO (Bi-directional Feature Enhancer + Language-Guided Top-K Selection + NMS-Free):
     Trích xuất tường minh T_raw (trước Feature Enhancer), M_V, M_T (sau Feature Enhancer),
     enc_outputs_class, topk_proposals, init_reference_points (Q), decoder logits, raw-text logits & boxes.
  2. OWLv2 (Late-Fusion Open-Vocab, KHÔNG có bi-directional enhancer -> M_T bất biến tuyệt đối).
  3. RT-DETR (Closed-Set NMS-Free Transformer reference nối mạch Paper 1 & 2).
  4. YOLO-World (Open-Vocab CNN hỗ trợ tùy chọn chế độ +NMS và Pre-NMS/NMS-free qua ultralytics).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    GroundingDinoConfig,
    GroundingDinoForObjectDetection,
    Owlv2Config,
    Owlv2ForObjectDetection,
    RTDetrConfig,
    RTDetrForObjectDetection,
)
from transformers.models.grounding_dino.modeling_grounding_dino import (
    generate_masks_with_special_tokens_and_transfer_map,
)

from paper_5_grounding_dino_security.core.coco_gt import box_cxcywh_to_xyxy
from paper_5_grounding_dino_security.core.dataset_loader import format_grounding_prompt


@dataclass
class PhraseTokenization:
    """Ánh xạ rõ ràng từ từng phrase trong prompt tới token spans trong input_ids."""

    phrases: List[str]
    prompt_text: str
    input_ids: torch.Tensor              # [1, L_tok]
    attention_mask: torch.Tensor         # [1, L_tok]
    phrase_token_spans: List[List[int]]  # Danh sách chỉ số token tương ứng từng phrase


@dataclass
class GroundingComponents:
    """Toàn bộ tensor nội bộ tại ranh giới Encoder -> Decoder phục vụ 2x2x2 Causal Surgery & RTC."""

    raw_text_features: torch.Tensor        # T_raw: [B, L_tok, D] trước Feature Enhancer (100% sạch)
    enhanced_vision_memory: torch.Tensor   # M_V:   [B, N_anc, D] sau Feature Enhancer
    enhanced_text_memory: torch.Tensor     # M_T:   [B, L_tok, D] sau Feature Enhancer (chịu ô nhiễm chéo)
    enc_outputs_class: torch.Tensor        # [B, N_anc, L_tok] điểm language-guided selection
    enc_outputs_coord_logits: torch.Tensor # [B, N_anc, 4]
    topk_proposals: torch.Tensor           # [B, K] chỉ số anchor được chọn
    init_reference_points: torch.Tensor    # Q_ref: [B, K, 4] trong [0, 1]
    target_embeds: torch.Tensor            # Q_tgt: [B, K, D]
    decoder_logits: torch.Tensor           # [B, K, L_tok] logits cuối từ M_T
    raw_text_decoder_logits: torch.Tensor  # [B, K, L_tok] logits cuối chấm bằng T_raw (cho RTC-SSQD)
    pred_boxes_cxcywh: torch.Tensor        # [B, K, 4] trong [0, 1]
    spatial_shapes: torch.Tensor           # [L_feat, 2]
    spatial_shapes_list: List[Tuple[int, int]]
    level_start_index: torch.Tensor
    valid_ratios: torch.Tensor
    vision_mask_flatten: torch.Tensor
    text_token_mask: torch.Tensor


@dataclass
class DecodedDetections:
    """Đầu ra phát hiện chuẩn hóa đồng nhất giữa Grounding DINO, OWLv2, RT-DETR và YOLO-World."""

    boxes_xyxy: np.ndarray                 # [N, 4] trong [0, 1]
    scores: np.ndarray                     # [N] xác suất max trên phrase
    raw_text_scores: np.ndarray            # [N] xác suất chấm bằng T_raw (cho RTC Gate)
    labels: List[str]                      # [N] nhãn cụm từ chữ thường
    phrase_ids: np.ndarray                 # [N] chỉ số cụm từ
    query_anchor_indices: np.ndarray       # [N] chỉ số anchor gốc (hoặc -1 nếu không có)


class DeterministicPhraseTokenizer:
    """Tokenizer xác định cho kiểm thử offline (tiny_offline=True), giữ đúng dấu phân cách '.'."""

    SEP_ID = 4

    def __init__(self, vocab_size: int = 100) -> None:
        self.vocab_size = max(32, int(vocab_size))

    def encode_phrases(self, phrases: Sequence[str], device: torch.device) -> PhraseTokenization:
        cleaned = [str(p).strip().lower().rstrip(".") for p in phrases if str(p).strip()]
        if not cleaned:
            cleaned = ["object"]
        ids: List[int] = [1]  # CLS/BOS
        spans: List[List[int]] = []
        for phrase in cleaned:
            words = phrase.split()
            span: List[int] = []
            for w in words:
                h = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:8], 16)
                tok_id = 5 + (h % (self.vocab_size - 6))
                span.append(len(ids))
                ids.append(tok_id)
            spans.append(span)
            ids.append(self.SEP_ID)  # dấu '.' phân cách cụm từ
        ids.append(2)  # EOS
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)
        return PhraseTokenization(
            phrases=cleaned,
            prompt_text=format_grounding_prompt(cleaned),
            input_ids=input_ids,
            attention_mask=attn_mask,
            phrase_token_spans=spans,
        )


def tokenize_phrases_hf(tokenizer: Any, phrases: Sequence[str], device: torch.device) -> PhraseTokenization:
    """Tokenize cụm từ bằng HuggingFace tokenizer thật và tính chính xác phrase_token_spans."""
    cleaned = [str(p).strip().lower().rstrip(".") for p in phrases if str(p).strip()]
    if not cleaned:
        cleaned = ["object"]
    prompt_text = format_grounding_prompt(cleaned)
    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True)
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)

    # Xác định ranh giới từng phrase theo vị trí dấu '.' trong chuỗi token
    dot_ids = tokenizer.encode(".", add_special_tokens=False)
    dot_id = dot_ids[0] if dot_ids else -1
    seq = input_ids[0].tolist()
    spans: List[List[int]] = []
    cur: List[int] = []
    for pos, tid in enumerate(seq):
        if pos == 0 or pos == len(seq) - 1:
            continue
        if tid == dot_id:
            if cur:
                spans.append(cur)
                cur = []
        else:
            cur.append(pos)
    if cur:
        spans.append(cur)

    # Bảo đảm khớp độ dài với cleaned phrases (fallback an toàn nếu tokenizer gộp)
    while len(spans) < len(cleaned):
        spans.append([min(1, len(seq) - 1)])
    spans = spans[: len(cleaned)]
    return PhraseTokenization(
        phrases=cleaned,
        prompt_text=prompt_text,
        input_ids=input_ids,
        attention_mask=attn_mask,
        phrase_token_spans=spans,
    )


def aggregate_phrase_logits(
    token_logits: torch.Tensor,
    phrase_spans: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Gom token-level logits [B, Q, L_tok] thành phrase-level logits [B, Q, P] bằng max trên span."""
    cols: List[torch.Tensor] = []
    max_len = token_logits.shape[-1]
    for span in phrase_spans:
        valid = [idx for idx in span if 0 <= idx < max_len]
        if not valid:
            valid = [0]
        cols.append(token_logits[..., valid].max(dim=-1).values)
    return torch.stack(cols, dim=-1)


class OpenVocabDetectorAdapter:
    """Giao diện chung thống nhất cho Grounding DINO, OWLv2, RT-DETR và optional YOLO-World."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        family: str,
        model_id: str,
        model_tag: str,
        image_size: int,
        image_mean: Tuple[float, float, float],
        image_std: Tuple[float, float, float],
        device: torch.device,
        has_bidirectional_enhancer: bool,
    ) -> None:
        self.family = family
        self.model_id = model_id
        self.model_tag = model_tag
        self.image_size = int(image_size)
        self.device = device
        self.has_bidirectional_enhancer = has_bidirectional_enhancer
        self.tokenizer = tokenizer
        if isinstance(model, nn.Module):
            self.model = model.to(device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        else:
            self.model = model
        self._mean = torch.tensor(image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        x = images_01.to(self.device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (x - self._mean) / self._std

    def tokenize_phrases(self, phrases: Sequence[str]) -> PhraseTokenization:
        if isinstance(self.tokenizer, DeterministicPhraseTokenizer):
            return self.tokenizer.encode_phrases(phrases, self.device)
        return tokenize_phrases_hf(self.tokenizer, phrases, self.device)

    def forward_grounding_components(
        self,
        images_01: torch.Tensor,
        tok: PhraseTokenization,
        return_grad: bool = False,
    ) -> GroundingComponents:
        """
        Chạy tường minh Grounding DINO đúng 100% luồng `modeling_grounding_dino.py`
        để trích xuất đầy đủ T_raw, M_V, M_T, topk_proposals, Q, decoder_logits & raw_text_decoder_logits.
        """
        if self.family != "grounding_dino":
            raise RuntimeError("forward_grounding_components chỉ áp dụng cho họ Grounding DINO.")

        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        with ctx:
            pixel_values = self.preprocess_images(images_01)
            m = self.model.model
            input_ids = tok.input_ids
            attention_mask = tok.attention_mask
            token_type_ids = torch.zeros_like(input_ids)
            text_self_attn_masks, position_ids = generate_masks_with_special_tokens_and_transfer_map(input_ids)
            text_token_mask = attention_mask.bool()
            if text_self_attn_masks.ndim == 3:
                text_self_attn_masks = text_self_attn_masks[:, None, :, :]

            # 1) Raw Text Features TRƯỚC Feature Enhancer (T_raw) — hoàn toàn độc lập với ảnh!
            text_outputs = m.text_backbone(
                input_ids, text_self_attn_masks, token_type_ids, position_ids, return_dict=True
            )
            raw_text_features = m.text_projection(text_outputs.last_hidden_state)

            # 2) Multi-scale Vision Backbone + Input Projections
            bsz, _, height, width = pixel_values.shape
            pixel_mask = torch.ones((bsz, height, width), dtype=torch.long, device=self.device)
            vision_features, pos_list = m.backbone(pixel_values, pixel_mask)
            feature_maps, masks = [], []
            for lvl, (src, msk) in enumerate(vision_features):
                feature_maps.append(m.input_proj_vision[lvl](src))
                masks.append(msk)
            if m.config.num_feature_levels > len(feature_maps):
                n_src = len(feature_maps)
                for lvl in range(n_src, m.config.num_feature_levels):
                    src = m.input_proj_vision[lvl](vision_features[-1][0] if lvl == n_src else feature_maps[-1])
                    msk = F.interpolate(pixel_mask[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = m.backbone.position_embedding(src, msk).to(src.dtype)
                    feature_maps.append(src)
                    masks.append(msk)
                    pos_list.append(pos_l)

            source_flat, mask_flat, pos_flat, spatial_shapes_list = [], [], [], []
            for lvl, (src, msk, pos_e) in enumerate(zip(feature_maps, masks, pos_list)):
                spatial_shapes_list.append((int(src.shape[2]), int(src.shape[3])))
                source_flat.append(src.flatten(2).transpose(1, 2))
                mask_flat.append(msk.flatten(1))
                pos_flat.append(pos_e.flatten(2).transpose(1, 2) + m.level_embed[lvl].view(1, 1, -1))

            source_flatten = torch.cat(source_flat, dim=1)
            mask_flatten = torch.cat(mask_flat, dim=1)
            lvl_pos_flatten = torch.cat(pos_flat, dim=1)
            spatial_shapes = torch.as_tensor(spatial_shapes_list, dtype=torch.long, device=self.device)
            level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
            valid_ratios = torch.stack([m.get_valid_ratio(msk, dtype=source_flatten.dtype) for msk in masks], dim=1)

            # 3) Bi-directional Feature Enhancer -> M_V và M_T (ô nhiễm chéo xảy ra tại đây)
            enc_out = m.encoder(
                vision_features=source_flatten,
                vision_attention_mask=~mask_flatten,
                vision_position_embedding=lvl_pos_flatten,
                spatial_shapes=spatial_shapes,
                spatial_shapes_list=spatial_shapes_list,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                text_features=raw_text_features,
                text_attention_mask=~text_token_mask,
                text_position_embedding=None,
                text_self_attention_masks=~text_self_attn_masks.squeeze(1),
                text_position_ids=position_ids,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            m_v = enc_out[0]
            m_t = enc_out[1]

            # 4) Language-Guided Top-K Query Selection
            obj_query_emb, output_proposals = m.generate_encoder_output_proposals(
                m_v, ~mask_flatten, spatial_shapes_list
            )
            enc_outputs_class = m.encoder_output_class_embed(obj_query_emb, m_t, text_token_mask)
            delta_bbox = m.encoder_output_bbox_embed(obj_query_emb)
            enc_outputs_coord_logits = delta_bbox + output_proposals

            topk = int(m.config.num_queries)
            topk_logits = enc_outputs_class.max(-1)[0]
            topk_proposals = torch.topk(topk_logits, topk, dim=1)[1]
            topk_coords_logits = torch.gather(
                enc_outputs_coord_logits, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )
            init_ref_points = topk_coords_logits.detach().sigmoid()

            if m.config.embedding_init_target or m.config.two_stage:
                target = m.query_position_embeddings.weight.unsqueeze(0).repeat(bsz, 1, 1)
            else:
                target = torch.gather(
                    obj_query_emb, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, m.d_model)
                ).detach()

            # 5) Cross-Modality Decoder + Prediction Heads
            dec_logits, raw_dec_logits, pred_boxes = self.run_decoder_with_components(
                m_v=m_v,
                m_t=m_t,
                t_raw=raw_text_features,
                target_embeds=target,
                init_reference_points=init_ref_points,
                spatial_shapes=spatial_shapes,
                spatial_shapes_list=spatial_shapes_list,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                vision_mask_flatten=mask_flatten,
                text_token_mask=text_token_mask,
            )

            return GroundingComponents(
                raw_text_features=raw_text_features,
                enhanced_vision_memory=m_v,
                enhanced_text_memory=m_t,
                enc_outputs_class=enc_outputs_class,
                enc_outputs_coord_logits=enc_outputs_coord_logits,
                topk_proposals=topk_proposals,
                init_reference_points=init_ref_points,
                target_embeds=target,
                decoder_logits=dec_logits,
                raw_text_decoder_logits=raw_dec_logits,
                pred_boxes_cxcywh=pred_boxes,
                spatial_shapes=spatial_shapes,
                spatial_shapes_list=spatial_shapes_list,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                vision_mask_flatten=mask_flatten,
                text_token_mask=text_token_mask,
            )

    def run_decoder_with_components(
        self,
        m_v: torch.Tensor,
        m_t: torch.Tensor,
        t_raw: torch.Tensor,
        target_embeds: torch.Tensor,
        init_reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        spatial_shapes_list: List[Tuple[int, int]],
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
        vision_mask_flatten: torch.Tensor,
        text_token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chạy tường minh Cross-Modality Decoder + class_embed + bbox_embed với bất kỳ bộ (M_V, M_T, Q) nào."""
        m = self.model.model
        dec_out = m.decoder(
            inputs_embeds=target_embeds,
            vision_encoder_hidden_states=m_v,
            vision_encoder_attention_mask=vision_mask_flatten,
            text_encoder_hidden_states=m_t,
            text_encoder_attention_mask=~text_token_mask,
            reference_points=init_reference_points,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            self_attn_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden_states = dec_out.intermediate_hidden_states
        inter_refs = dec_out.intermediate_reference_points
        last_lvl = hidden_states.shape[1] - 1
        ref = init_reference_points if last_lvl == 0 else inter_refs[:, last_lvl - 1]
        ref_logit = torch.special.logit(ref, eps=1e-5)

        dec_logits = self.model.class_embed[last_lvl](
            vision_hidden_state=hidden_states[:, last_lvl],
            text_hidden_state=m_t,
            text_token_mask=text_token_mask,
        )
        raw_dec_logits = self.model.class_embed[last_lvl](
            vision_hidden_state=hidden_states[:, last_lvl],
            text_hidden_state=t_raw,
            text_token_mask=text_token_mask,
        )
        delta_bbox = self.model.bbox_embed[last_lvl](hidden_states[:, last_lvl])
        if ref_logit.shape[-1] == 4:
            coord_logits = delta_bbox + ref_logit
        else:
            delta_bbox = delta_bbox.clone()
            delta_bbox[..., :2] = delta_bbox[..., :2] + ref_logit
            coord_logits = delta_bbox
        pred_boxes = coord_logits.sigmoid()
        return dec_logits, raw_dec_logits, pred_boxes

    @torch.no_grad()
    def predict_detections(
        self,
        image_01: torch.Tensor,
        phrases: Sequence[str],
        box_threshold: float = 0.35,
        max_detections: int = 100,
        yolo_apply_nms: bool = True,
    ) -> Tuple[DecodedDetections, Optional[GroundingComponents]]:
        """Suy luận phát hiện chuẩn hóa cho cả 4 paradigm (Grounding DINO, OWLv2, RT-DETR, YOLO-World)."""
        x = image_01.unsqueeze(0) if image_01.ndim == 3 else image_01
        if self.family == "grounding_dino":
            tok = self.tokenize_phrases(phrases)
            comp = self.forward_grounding_components(x, tok, return_grad=False)
            det = decode_grounding_components(
                decoder_logits=comp.decoder_logits[0],
                raw_text_decoder_logits=comp.raw_text_decoder_logits[0],
                pred_boxes_cxcywh=comp.pred_boxes_cxcywh[0],
                topk_proposals=comp.topk_proposals[0],
                tok=tok,
                box_threshold=box_threshold,
                max_detections=max_detections,
            )
            return det, comp

        if self.family == "owlv2":
            return self._predict_owlv2(x, phrases, box_threshold, max_detections), None

        if self.family == "rtdetr":
            return self._predict_rtdetr(x, phrases, box_threshold, max_detections), None

        if self.family == "yolo_world":
            return self._predict_yolo_world(x, phrases, box_threshold, max_detections, apply_nms=yolo_apply_nms), None

        raise ValueError(f"Họ detector không hỗ trợ: {self.family}")

    def encode_owlv2_phrases(self, phrases: Sequence[str]) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """Mã hóa cụm từ đúng chuẩn OWLv2 (HuggingFace CLIP BPE max_length=16 hoặc deterministic offline)."""
        cleaned = [str(p).strip().lower() for p in phrases] or ["object"]
        if isinstance(self.tokenizer, DeterministicPhraseTokenizer):
            ids_list = []
            max_l = 8
            for p in cleaned:
                h = int(hashlib.sha256(p.encode("utf-8")).hexdigest()[:8], 16)
                row = [1, 5 + (h % 90), 2] + [0] * (max_l - 3)
                ids_list.append(row[:max_l])
            input_ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
            attn_mask = (input_ids != 0).long()
        else:
            max_pos = int(getattr(getattr(self.model.config, "text_config", None), "max_position_embeddings", 16))
            enc = self.tokenizer(
                cleaned,
                return_tensors="pt",
                padding="max_length",
                max_length=max_pos,
                truncation=True,
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc.get("attention_mask", (input_ids != 0).long()).to(self.device)
        return cleaned, input_ids, attn_mask

    def _predict_owlv2(
        self,
        x: torch.Tensor,
        phrases: Sequence[str],
        box_threshold: float,
        max_detections: int,
    ) -> DecodedDetections:
        pv = self.preprocess_images(x)
        cleaned, input_ids, attn_mask = self.encode_owlv2_phrases(phrases)

        out = self.model(pixel_values=pv, input_ids=input_ids, attention_mask=attn_mask)
        probs = torch.sigmoid(out.logits[0].float())  # [Q, P]
        scores, p_idx = probs.max(dim=-1)
        order = torch.argsort(scores, descending=True)[:max_detections]
        keep = order[scores[order] >= box_threshold]
        boxes = box_cxcywh_to_xyxy(out.pred_boxes[0].float()).clamp(0.0, 1.0)
        sc_np = scores[keep].cpu().numpy().astype(np.float64)
        pi_np = p_idx[keep].cpu().numpy().astype(np.int64)
        return DecodedDetections(
            boxes_xyxy=boxes[keep].cpu().numpy().astype(np.float64),
            scores=sc_np,
            raw_text_scores=sc_np.copy(),  # OWLv2 không có bi-directional enhancer nên M_T == T_raw
            labels=[cleaned[int(i)] for i in pi_np],
            phrase_ids=pi_np,
            query_anchor_indices=keep.cpu().numpy().astype(np.int64),
        )

    def _predict_rtdetr(
        self,
        x: torch.Tensor,
        phrases: Sequence[str],
        box_threshold: float,
        max_detections: int,
    ) -> DecodedDetections:
        pv = self.preprocess_images(x)
        out = self.model(pixel_values=pv)
        probs = torch.sigmoid(out.logits[0].float())
        scores, cls_idx = probs.max(dim=-1)
        order = torch.argsort(scores, descending=True)[:max_detections]
        keep = order[scores[order] >= box_threshold]
        boxes = box_cxcywh_to_xyxy(out.pred_boxes[0].float()).clamp(0.0, 1.0)
        id2label = getattr(self.model.config, "id2label", {})
        sc_np = scores[keep].cpu().numpy().astype(np.float64)
        ci_np = cls_idx[keep].cpu().numpy().astype(np.int64)
        labels = [str(id2label.get(int(c), phrases[int(c) % max(1, len(phrases))])).lower() for c in ci_np]
        return DecodedDetections(
            boxes_xyxy=boxes[keep].cpu().numpy().astype(np.float64),
            scores=sc_np,
            raw_text_scores=sc_np.copy(),
            labels=labels,
            phrase_ids=ci_np,
            query_anchor_indices=keep.cpu().numpy().astype(np.int64),
        )

    def _predict_yolo_world(
        self,
        x: torch.Tensor,
        phrases: Sequence[str],
        box_threshold: float,
        max_detections: int,
        apply_nms: bool = True,
    ) -> DecodedDetections:
        cleaned = [str(p).strip().lower() for p in phrases] or ["object"]
        self.model.set_classes(cleaned)
        arr = (x[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        res = self.model.predict(
            arr,
            conf=box_threshold,
            iou=0.50 if apply_nms else 0.999,
            max_det=max_detections,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return DecodedDetections(
                boxes_xyxy=np.zeros((0, 4), dtype=np.float64),
                scores=np.zeros((0,), dtype=np.float64),
                raw_text_scores=np.zeros((0,), dtype=np.float64),
                labels=[],
                phrase_ids=np.zeros((0,), dtype=np.int64),
                query_anchor_indices=np.zeros((0,), dtype=np.int64),
            )
        xyxyn = res.boxes.xyxyn.detach().cpu().numpy().astype(np.float64)
        conf = res.boxes.conf.detach().cpu().numpy().astype(np.float64)
        cls = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
        return DecodedDetections(
            boxes_xyxy=xyxyn,
            scores=conf,
            raw_text_scores=conf.copy(),
            labels=[cleaned[int(c) % len(cleaned)] for c in cls],
            phrase_ids=cls,
            query_anchor_indices=np.full(cls.shape, -1, dtype=np.int64),
        )


def decode_grounding_components(
    decoder_logits: torch.Tensor,
    raw_text_decoder_logits: torch.Tensor,
    pred_boxes_cxcywh: torch.Tensor,
    topk_proposals: torch.Tensor,
    tok: PhraseTokenization,
    box_threshold: float = 0.35,
    max_detections: int = 100,
) -> DecodedDetections:
    """Giải mã thống nhất 1 ảnh Grounding DINO (kèm raw_text_scores cho RTC-SSQD)."""
    p_logits = aggregate_phrase_logits(decoder_logits.unsqueeze(0), tok.phrase_token_spans)[0]
    p_raw_logits = aggregate_phrase_logits(raw_text_decoder_logits.unsqueeze(0), tok.phrase_token_spans)[0]
    probs = torch.sigmoid(p_logits.float())
    raw_probs = torch.sigmoid(p_raw_logits.float())

    scores, phrase_ids = probs.max(dim=-1)
    raw_scores = raw_probs.gather(1, phrase_ids.unsqueeze(-1)).squeeze(-1)

    order = torch.argsort(scores, descending=True)[:max_detections]
    keep = order[scores[order] >= box_threshold]
    boxes = box_cxcywh_to_xyxy(pred_boxes_cxcywh.float()).clamp(0.0, 1.0)

    pi_np = phrase_ids[keep].cpu().numpy().astype(np.int64)
    return DecodedDetections(
        boxes_xyxy=boxes[keep].cpu().numpy().astype(np.float64),
        scores=scores[keep].cpu().numpy().astype(np.float64),
        raw_text_scores=raw_scores[keep].cpu().numpy().astype(np.float64),
        labels=[tok.phrases[int(i)] for i in pi_np],
        phrase_ids=pi_np,
        query_anchor_indices=topk_proposals[keep].cpu().numpy().astype(np.int64),
    )


def _infer_detector_family(model_id: str) -> str:
    low = model_id.lower()
    if "owlv2" in low or "owl" in low:
        return "owlv2"
    if "rtdetr" in low or "rt_detr" in low:
        return "rtdetr"
    if "world" in low and low.endswith(".pt"):
        return "yolo_world"
    return "grounding_dino"


def build_tiny_offline_detector(
    model_alias: str,
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    image_size: int = 128,
) -> OpenVocabDetectorAdapter:
    """Khởi tạo đúng lớp `transformers` thật kích thước tiny để kiểm thử offline 100% trên CPU."""
    family = _infer_detector_family(resolved_id)
    seed_int = int(hashlib.sha256(model_tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed_int)
    try:
        tok = DeterministicPhraseTokenizer(vocab_size=100)
        if family == "grounding_dino":
            gd_img = max(128, int(image_size))
            cfg = GroundingDinoConfig(
                backbone_config=dict(
                    model_type="swin",
                    image_size=gd_img,
                    patch_size=4,
                    num_channels=3,
                    embed_dim=16,
                    depths=[1, 1, 1, 1],
                    num_heads=[2, 2, 2, 2],
                    window_size=4,
                    out_features=["stage2", "stage3", "stage4"],
                ),
                text_config=dict(
                    model_type="bert",
                    vocab_size=100,
                    hidden_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=64,
                ),
                d_model=32,
                encoder_layers=1,
                decoder_layers=2,
                encoder_attention_heads=4,
                decoder_attention_heads=4,
                encoder_ffn_dim=64,
                decoder_ffn_dim=64,
                num_queries=24,
                num_feature_levels=4,
            )
            model = GroundingDinoForObjectDetection(cfg)
            return OpenVocabDetectorAdapter(
                model=model,
                tokenizer=tok,
                family="grounding_dino",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=gd_img,
                image_mean=(0.485, 0.456, 0.406),
                image_std=(0.229, 0.224, 0.225),
                device=device,
                has_bidirectional_enhancer=True,
            )

        if family == "owlv2":
            owl_img = 64
            cfg = Owlv2Config(
                projection_dim=32,
                text_config=dict(
                    vocab_size=100,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    max_position_embeddings=16,
                    bos_token_id=1,
                    eos_token_id=2,
                ),
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    image_size=owl_img,
                    patch_size=16,
                ),
            )
            model = Owlv2ForObjectDetection(cfg)
            return OpenVocabDetectorAdapter(
                model=model,
                tokenizer=tok,
                family="owlv2",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=owl_img,
                image_mean=(0.48145466, 0.4578275, 0.40821073),
                image_std=(0.26862954, 0.26130258, 0.27577711),
                device=device,
                has_bidirectional_enhancer=False,
            )

        if family == "rtdetr":
            rt_img = 128
            cfg = RTDetrConfig(
                backbone_config=dict(
                    model_type="resnet",
                    num_channels=3,
                    embedding_size=16,
                    hidden_sizes=[16, 32, 64, 64],
                    depths=[1, 1, 1, 1],
                    layer_type="basic",
                    out_features=["stage2", "stage3", "stage4"],
                ),
                encoder_in_channels=[32, 64, 64],
                encoder_hidden_dim=32,
                decoder_in_channels=[32, 32, 32],
                d_model=32,
                encoder_layers=1,
                decoder_layers=2,
                encoder_attention_heads=4,
                decoder_attention_heads=4,
                encoder_ffn_dim=64,
                decoder_ffn_dim=64,
                num_queries=24,
                num_labels=12,
                feat_strides=[8, 16, 32],
                decode_anchor_box_size=0.05,
            )
            model = RTDetrForObjectDetection(cfg)
            return OpenVocabDetectorAdapter(
                model=model,
                tokenizer=tok,
                family="rtdetr",
                model_id=resolved_id,
                model_tag=model_tag,
                image_size=rt_img,
                image_mean=(0.0, 0.0, 0.0),
                image_std=(1.0, 1.0, 1.0),
                device=device,
                has_bidirectional_enhancer=False,
            )
        raise ValueError(f"Họ mô hình tiny offline chưa hỗ trợ: {family}")
    finally:
        torch.random.set_rng_state(gen_state)


def load_detector_adapter(
    model_alias_or_id: str,
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    tiny_offline: bool = False,
    tiny_image_size: int = 128,
) -> OpenVocabDetectorAdapter:
    """Nạp detector theo chế độ Production (HuggingFace/Ultralytics) hoặc Tiny Offline."""
    if tiny_offline:
        return build_tiny_offline_detector(
            model_alias=model_alias_or_id,
            resolved_id=resolved_id,
            model_tag=model_tag,
            device=device,
            image_size=tiny_image_size,
        )

    family = _infer_detector_family(resolved_id)
    if family == "yolo_world":
        from ultralytics import YOLOWorld
        model = YOLOWorld(resolved_id)
        return OpenVocabDetectorAdapter(
            model=model,
            tokenizer=None,
            family="yolo_world",
            model_id=resolved_id,
            model_tag=model_tag,
            image_size=640,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
            device=device,
            has_bidirectional_enhancer=False,
        )

    processor = AutoProcessor.from_pretrained(resolved_id)
    if family == "rtdetr":
        model = RTDetrForObjectDetection.from_pretrained(resolved_id)
        img_size = 640
    else:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(resolved_id)
        img_proc = getattr(processor, "image_processor", processor)
        size_cfg = getattr(img_proc, "size", 800)
        if isinstance(size_cfg, dict):
            img_size = int(size_cfg.get("height") or size_cfg.get("shortest_edge") or 640)
        else:
            img_size = int(size_cfg)
    img_proc = getattr(processor, "image_processor", processor)
    mean = tuple(getattr(img_proc, "image_mean", (0.485, 0.456, 0.406)))
    std = tuple(getattr(img_proc, "image_std", (0.229, 0.224, 0.225)))
    tokenizer = getattr(processor, "tokenizer", None)
    return OpenVocabDetectorAdapter(
        model=model,
        tokenizer=tokenizer,
        family=family,
        model_id=resolved_id,
        model_tag=model_tag,
        image_size=img_size,
        image_mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        image_std=(float(std[0]), float(std[1]), float(std[2])),
        device=device,
        has_bidirectional_enhancer=(family == "grounding_dino"),
    )
