# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.frozen_memory_sensitivity
Mục đích: Triển khai đầy đủ RQ3 (Frozen-Memory Geometric & Semantic Sensitivity) cho Paper 5:
  Trên bộ nhớ đóng băng (M_V_clean, M_T_clean), so sánh chính xác 4 can thiệp có kiểm soát:
    1. slot_permutation       : Hoán vị thứ tự K queries (kiểm chứng permutation invariance).
    2. center_translation_iou : Dịch tâm (cx, cy) sao cho IoU giảm đúng mức delta_iou mục tiêu.
    3. scale_shift_iou        : Co/giãn (w, h) sao cho IoU giảm đúng cùng mức delta_iou mục tiêu.
    4. phrase_misalignment    : Giữ nguyên M_V và Q, nhưng hoán vị vòng (cyclic roll) các cụm từ
                                trên M_T để tách độ nhạy ngữ nghĩa khỏi sai lệch hình học.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from paper_5_grounding_dino_security.core.adapters import (
    OpenVocabDetectorAdapter,
    PhraseTokenization,
    decode_grounding_components,
)
from paper_5_grounding_dino_security.core.coco_gt import box_cxcywh_to_xyxy, compute_iou_and_iomin_matrices
from paper_5_grounding_dino_security.core.matcher import match_open_vocab_detections


def perturb_boxes_exact_scale_iou(boxes_cxcywh: torch.Tensor, delta_iou: float) -> torch.Tensor:
    """
    Co chiều (w, h) bằng hệ số s = sqrt(1 - delta_iou) giữ nguyên tâm (cx, cy):
    khi hộp con nằm trọn trong hộp gốc, IoU = s^2 = 1 - delta_iou chính xác tuyệt đối.
    """
    target_iou = max(0.05, min(0.99, 1.0 - float(delta_iou)))
    scale = math.sqrt(target_iou)
    out = boxes_cxcywh.clone()
    out[..., 2:4] = torch.clamp(out[..., 2:4] * scale, min=1e-4, max=1.0)
    return out


def perturb_boxes_exact_center_iou(boxes_cxcywh: torch.Tensor, delta_iou: float) -> torch.Tensor:
    """
    Dịch chuyển tâm theo trục x một khoảng dx = w * (1 - target_iou) / (1 + target_iou):
    với hai hộp cùng kích thước (w, h) dịch theo 1 trục,
    IoU = (w - dx) / (w + dx) = target_iou = 1 - delta_iou chính xác giải tích.
    """
    target_iou = max(0.05, min(0.99, 1.0 - float(delta_iou)))
    shift_frac = (1.0 - target_iou) / (1.0 + target_iou)
    out = boxes_cxcywh.clone()
    dx = out[..., 2] * shift_frac
    # Dịch về phía còn nhiều khoảng trống trong [0, 1] để tránh bị kẹp biên
    sign = torch.where(out[..., 0] <= 0.5, torch.ones_like(dx), -torch.ones_like(dx))
    out[..., 0] = torch.clamp(out[..., 0] + sign * dx, min=1e-4, max=1.0 - 1e-4)
    return out


def misalign_phrase_tokens_on_mt(m_t: torch.Tensor, tok: PhraseTokenization) -> torch.Tensor:
    """Hoán vị vòng biểu diễn các phrase spans trên M_T (giữ nguyên special tokens)."""
    out = m_t.clone()
    spans = tok.phrase_token_spans
    if len(spans) < 2:
        return out
    flat_positions = [pos for span in spans for pos in span if 0 <= pos < m_t.shape[1]]
    if len(flat_positions) < 2:
        return out
    shift = max(1, len(spans[0]))
    rolled = flat_positions[shift:] + flat_positions[:shift]
    for dst_pos, src_pos in zip(flat_positions, rolled):
        out[:, dst_pos, :] = m_t[:, src_pos, :]
    return out


@torch.no_grad()
def run_frozen_memory_sensitivity(
    adapter: OpenVocabDetectorAdapter,
    clean_image: torch.Tensor,
    tok: PhraseTokenization,
    gt_boxes_xyxy: np.ndarray,
    gt_labels: Sequence[str],
    negative_phrases: Sequence[str],
    delta_iou_levels: Sequence[float] = (0.20, 0.50, 0.80),
    box_threshold: float = 0.35,
    max_detections: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chạy đầy đủ RQ3 Frozen-Memory Sensitivity trên 1 ảnh với Grounding DINO."""
    clean_x = clean_image.unsqueeze(0) if clean_image.ndim == 3 else clean_image
    comp = adapter.forward_grounding_components(clean_x, tok, return_grad=False)

    def _eval_with(m_t_cur: torch.Tensor, q_ref_cur: torch.Tensor, q_tgt_cur: torch.Tensor, q_idx_cur: torch.Tensor) -> Dict[str, Any]:
        dec_l, raw_l, boxes = adapter.run_decoder_with_components(
            m_v=comp.enhanced_vision_memory,
            m_t=m_t_cur,
            t_raw=comp.raw_text_features,
            target_embeds=q_tgt_cur,
            init_reference_points=q_ref_cur,
            spatial_shapes=comp.spatial_shapes,
            spatial_shapes_list=comp.spatial_shapes_list,
            level_start_index=comp.level_start_index,
            valid_ratios=comp.valid_ratios,
            vision_mask_flatten=comp.vision_mask_flatten,
            text_token_mask=comp.text_token_mask,
        )
        det = decode_grounding_components(
            dec_l[0], raw_l[0], boxes[0], q_idx_cur[0], tok, box_threshold=box_threshold, max_detections=max_detections
        )
        matched = match_open_vocab_detections(
            det.boxes_xyxy, det.scores, det.labels, gt_boxes_xyxy, gt_labels, negative_phrases
        )
        return {
            "active": int(matched["active"]),
            "f1": float(matched["f1"]),
            "recall": float(matched["recall"]),
            "phantoms": int(matched["total_phantoms"]),
            "mean_score": float(np.mean(det.scores)) if det.scores.size else 0.0,
        }

    base_res = _eval_with(comp.enhanced_text_memory, comp.init_reference_points, comp.target_embeds, comp.topk_proposals)

    # 1. Slot permutation
    gen = torch.Generator(device=comp.init_reference_points.device).manual_seed(seed)
    perm = torch.randperm(comp.init_reference_points.shape[1], generator=gen, device=comp.init_reference_points.device)
    perm_res = _eval_with(
        comp.enhanced_text_memory,
        comp.init_reference_points[:, perm, :],
        comp.target_embeds[:, perm, :],
        comp.topk_proposals[:, perm],
    )

    # 2. Phrase-span misalignment (giữ nguyên hoàn toàn M_V và Q)
    mt_mis = misalign_phrase_tokens_on_mt(comp.enhanced_text_memory, tok)
    phrase_res = _eval_with(mt_mis, comp.init_reference_points, comp.target_embeds, comp.topk_proposals)

    # 3. Exact IoU-drop matched Center Translation vs. Scale Shift
    iou_matched_rows: List[Dict[str, Any]] = []
    orig_xyxy = box_cxcywh_to_xyxy(comp.init_reference_points[0]).clamp(0.0, 1.0).cpu().numpy()
    for d_iou in delta_iou_levels:
        q_center = perturb_boxes_exact_center_iou(comp.init_reference_points, float(d_iou))
        q_scale = perturb_boxes_exact_scale_iou(comp.init_reference_points, float(d_iou))

        c_xyxy = box_cxcywh_to_xyxy(q_center[0]).clamp(0.0, 1.0).cpu().numpy()
        s_xyxy = box_cxcywh_to_xyxy(q_scale[0]).clamp(0.0, 1.0).cpu().numpy()
        c_iou_diag = np.diag(compute_iou_and_iomin_matrices(orig_xyxy, c_xyxy)[0])
        s_iou_diag = np.diag(compute_iou_and_iomin_matrices(orig_xyxy, s_xyxy)[0])

        res_c = _eval_with(comp.enhanced_text_memory, q_center, comp.target_embeds, comp.topk_proposals)
        res_s = _eval_with(comp.enhanced_text_memory, q_scale, comp.target_embeds, comp.topk_proposals)
        iou_matched_rows.append({
            "target_delta_iou": float(d_iou),
            "achieved_center_delta_iou": float(1.0 - np.mean(c_iou_diag)),
            "achieved_scale_delta_iou": float(1.0 - np.mean(s_iou_diag)),
            "center_f1": res_c["f1"],
            "scale_f1": res_s["f1"],
            "center_vs_scale_f1_gap": float(res_s["f1"] - res_c["f1"]),
            "center_mean_score": res_c["mean_score"],
            "scale_mean_score": res_s["mean_score"],
        })

    return {
        "clean_ref": base_res,
        "slot_permutation": perm_res,
        "phrase_misalignment": phrase_res,
        "iou_matched_geometric": iou_matched_rows,
    }
