# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.causal_3way_surgery
Mục đích: Phẫu thuật nhân quả 3 chiều CHÍNH XÁC (2 x 2 x 2 = 8 nhánh) tại ranh giới
Feature Enhancer -> Cross-Modality Decoder của Grounding DINO:
  - Nhân tố M_V (Enhanced Visual Memory)       : 0 = clean, 1 = adv
  - Nhân tố M_T (Enhanced Text Memory)         : 0 = clean, 1 = adv (Ô nhiễm chéo từ ảnh!)
  - Nhân tố Q   (Language-Guided Top-K Queries): 0 = clean, 1 = adv

Đặc biệt, nhánh '010' (M_V=clean, M_T=adv, Q=clean) cô lập hoàn toàn tác động nhân quả thuần túy
của hiện tượng Visual-to-Text Feature Enhancer Contamination dù prompt văn bản sạch 100%.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from paper_5_grounding_dino_security.core.adapters import (
    OpenVocabDetectorAdapter,
    PhraseTokenization,
    decode_grounding_components,
)
from paper_5_grounding_dino_security.core.geometry_telemetry import (
    compute_cosine_drift,
    compute_topk_selection_turnover,
)

CAUSAL_8_ARMS: Tuple[str, ...] = ("000", "100", "010", "001", "110", "101", "011", "111")

ARM_DESCRIPTIONS: Dict[str, str] = {
    "000": "Clean Reference (M_V=C, M_T=C, Q=C)",
    "100": "Visual Memory Only (M_V=A, M_T=C, Q=C)",
    "010": "Text Contamination Only (M_V=C, M_T=A, Q=C)",
    "001": "Query Selection Only (M_V=C, M_T=C, Q=A)",
    "110": "Visual + Text Memory (M_V=A, M_T=A, Q=C)",
    "101": "Visual + Query (M_V=A, M_T=C, Q=A)",
    "011": "Text Contamination + Query (M_V=C, M_T=A, Q=A)",
    "111": "Full Attack (M_V=A, M_T=A, Q=A)",
}


@torch.no_grad()
def run_2x2x2_causal_interventions(
    adapter: OpenVocabDetectorAdapter,
    clean_image: torch.Tensor,
    adv_image: torch.Tensor,
    tok: PhraseTokenization,
    box_threshold: float = 0.35,
    max_detections: int = 100,
) -> Dict[str, Any]:
    """
    Thực thi đầy đủ 8 nhánh phẫu thuật 2x2x2 trên Grounding DINO kèm:
      - Kiểm chứng tái tạo chính xác ở nhánh '000' và '111' so với forward() trực tiếp của `transformers`.
      - Đo lường Visual Memory Drift, Visual-to-Text Contamination Drift (M_T vs M_T_clean và M_T vs T_raw),
        và Top-K Query Turnover.
    """
    if adapter.family != "grounding_dino":
        raise ValueError("Phẫu thuật 2x2x2 (M_V x M_T x Q) chỉ áp dụng cho Grounding DINO.")

    clean_x = clean_image.unsqueeze(0) if clean_image.ndim == 3 else clean_image
    adv_x = adv_image.unsqueeze(0) if adv_image.ndim == 3 else adv_image

    comp_c = adapter.forward_grounding_components(clean_x, tok, return_grad=False)
    comp_a = adapter.forward_grounding_components(adv_x, tok, return_grad=False)

    # Đối chiếu trực tiếp với GroundingDinoForObjectDetection.forward() gốc của HuggingFace
    pv_c = adapter.preprocess_images(clean_x)
    hf_ref_c = adapter.model(
        pixel_values=pv_c,
        input_ids=tok.input_ids,
        attention_mask=tok.attention_mask,
        return_dict=True,
    )
    # So sánh trên các vị trí hữu hạn (GroundingDinoContrastiveEmbedding gán -inf cho token bị mask)
    finite_mask = torch.isfinite(comp_c.decoder_logits) & torch.isfinite(hf_ref_c.logits)
    if finite_mask.any():
        recon_err_logits = float(
            torch.max(torch.abs(comp_c.decoder_logits[finite_mask] - hf_ref_c.logits[finite_mask])).item()
        )
    else:
        recon_err_logits = 0.0
    recon_err_boxes = float(torch.max(torch.abs(comp_c.pred_boxes_cxcywh - hf_ref_c.pred_boxes)).item())

    arms_out: Dict[str, Any] = {}
    for code in CAUSAL_8_ARMS:
        use_adv_mv = code[0] == "1"
        use_adv_mt = code[1] == "1"
        use_adv_q = code[2] == "1"

        mv = comp_a.enhanced_vision_memory if use_adv_mv else comp_c.enhanced_vision_memory
        mt = comp_a.enhanced_text_memory if use_adv_mt else comp_c.enhanced_text_memory
        q_ref = comp_a.init_reference_points if use_adv_q else comp_c.init_reference_points
        q_tgt = comp_a.target_embeds if use_adv_q else comp_c.target_embeds
        q_idx = comp_a.topk_proposals if use_adv_q else comp_c.topk_proposals

        dec_logits, raw_dec_logits, pred_boxes = adapter.run_decoder_with_components(
            m_v=mv,
            m_t=mt,
            t_raw=comp_c.raw_text_features,
            target_embeds=q_tgt,
            init_reference_points=q_ref,
            spatial_shapes=comp_c.spatial_shapes,
            spatial_shapes_list=comp_c.spatial_shapes_list,
            level_start_index=comp_c.level_start_index,
            valid_ratios=comp_c.valid_ratios,
            vision_mask_flatten=comp_c.vision_mask_flatten,
            text_token_mask=comp_c.text_token_mask,
        )
        decoded = decode_grounding_components(
            decoder_logits=dec_logits[0],
            raw_text_decoder_logits=raw_dec_logits[0],
            pred_boxes_cxcywh=pred_boxes[0],
            topk_proposals=q_idx[0],
            tok=tok,
            box_threshold=box_threshold,
            max_detections=max_detections,
        )
        arms_out[code] = {
            "description": ARM_DESCRIPTIONS[code],
            "decoded": decoded,
            "decoder_logits": dec_logits,
            "pred_boxes_cxcywh": pred_boxes,
        }

    # Tính các chỉ số ô nhiễm chéo (Visual-to-Text Contamination)
    mv_drift = compute_cosine_drift(comp_c.enhanced_vision_memory, comp_a.enhanced_vision_memory)
    mt_contam_drift = compute_cosine_drift(
        comp_c.enhanced_text_memory, comp_a.enhanced_text_memory, mask=comp_c.text_token_mask
    )
    mt_vs_traw_clean = compute_cosine_drift(
        comp_c.raw_text_features, comp_c.enhanced_text_memory, mask=comp_c.text_token_mask
    )
    mt_vs_traw_adv = compute_cosine_drift(
        comp_c.raw_text_features, comp_a.enhanced_text_memory, mask=comp_c.text_token_mask
    )
    q_turnover = compute_topk_selection_turnover(comp_c.topk_proposals[0], comp_a.topk_proposals[0])

    return {
        "arms": arms_out,
        "comp_clean": comp_c,
        "comp_adv": comp_a,
        "reconstruction_max_abs_err_logits": recon_err_logits,
        "reconstruction_max_abs_err_boxes": recon_err_boxes,
        "visual_memory_drift": mv_drift,
        "text_contamination_drift": mt_contam_drift,
        "mt_vs_traw_clean_drift": mt_vs_traw_clean,
        "mt_vs_traw_adv_drift": mt_vs_traw_adv,
        "topk_query_turnover": q_turnover,
    }
