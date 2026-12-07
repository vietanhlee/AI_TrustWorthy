# -*- coding: utf-8 -*-
"""Kiểm thử Adapters (Grounding DINO, OWLv2, RT-DETR) & Phẫu thuật nhân quả 3 chiều 2x2x2."""

from __future__ import annotations

import pytest
import torch

from paper_5_grounding_dino_security.core.causal_3way_surgery import (
    CAUSAL_8_ARMS,
    run_2x2x2_causal_interventions,
)
from paper_5_grounding_dino_security.core.dataset_loader import build_prompt_phrases_for_regime


@pytest.mark.parametrize("det_key", ["grounding_dino", "owlv2", "rtdetr"])
def test_three_detector_paradigms_predict_cleanly(tiny_detectors, synthetic_ov_bundle, det_key: str):
    adapter = tiny_detectors[det_key]
    sample = synthetic_ov_bundle.eval_samples[0]
    phrases = build_prompt_phrases_for_regime(sample, synthetic_ov_bundle.vocabulary, "mixed_pos_neg")
    det, comp = adapter.predict_detections(sample.image_tensor, phrases, box_threshold=0.0, max_detections=20)
    assert det.boxes_xyxy.ndim == 2 and det.boxes_xyxy.shape[1] == 4
    assert det.scores.size == len(det.labels) == det.raw_text_scores.size
    if det_key == "grounding_dino":
        assert comp is not None
        assert comp.raw_text_features.shape == comp.enhanced_text_memory.shape


def test_exact_2x2x2_causal_reconstruction_and_text_contamination(tiny_detectors, synthetic_ov_bundle):
    adapter = tiny_detectors["grounding_dino"]
    sample = synthetic_ov_bundle.eval_samples[0]
    phrases = build_prompt_phrases_for_regime(sample, synthetic_ov_bundle.vocabulary, "mixed_pos_neg")
    tok = adapter.tokenize_phrases(phrases)

    clean_x = sample.image_tensor
    gen = torch.Generator().manual_seed(2026)
    adv_x = torch.clamp(clean_x + 0.25 * torch.randn(clean_x.shape, generator=gen), 0.0, 1.0)
    res = run_2x2x2_causal_interventions(adapter, clean_x, adv_x, tok, box_threshold=0.0, max_detections=20)

    # Tái tạo chính xác khớp 100% với GroundingDinoForObjectDetection.forward() gốc của HuggingFace
    assert res["reconstruction_max_abs_err_logits"] < 1e-4
    assert res["reconstruction_max_abs_err_boxes"] < 1e-4
    assert set(res["arms"].keys()) == set(CAUSAL_8_ARMS)

    # Xác nhận hiện tượng Visual-to-Text Contamination thực sự xảy ra qua bi-directional Feature Enhancer
    assert res["text_contamination_drift"] > 0.0
    # Nhánh '010' (chỉ hoán đổi M_T) phải tạo ra khác biệt thực sự trên decoder logits (các token hữu hạn) so với nhánh '000'
    l_010 = res["arms"]["010"]["decoder_logits"]
    l_000 = res["arms"]["000"]["decoder_logits"]
    valid = torch.isfinite(l_010) & torch.isfinite(l_000)
    diff_010 = float(torch.max(torch.abs(l_010[valid] - l_000[valid])).item())
    assert diff_010 > 1e-5


def test_rq3_frozen_memory_center_scale_and_phrase_misalignment(tiny_detectors, synthetic_ov_bundle):
    from paper_5_grounding_dino_security.core.frozen_memory_sensitivity import run_frozen_memory_sensitivity

    adapter = tiny_detectors["grounding_dino"]
    sample = synthetic_ov_bundle.eval_samples[0]
    phrases = build_prompt_phrases_for_regime(sample, synthetic_ov_bundle.vocabulary, "mixed_pos_neg")
    tok = adapter.tokenize_phrases(phrases)
    res = run_frozen_memory_sensitivity(
        adapter=adapter,
        clean_image=sample.image_tensor,
        tok=tok,
        gt_boxes_xyxy=sample.gt_boxes_xyxy,
        gt_labels=sample.gt_labels,
        negative_phrases=sample.negative_phrases,
        delta_iou_levels=(0.20, 0.50),
        box_threshold=0.0,
    )
    assert len(res["iou_matched_geometric"]) == 2
    for row in res["iou_matched_geometric"]:
        # Độ lệch IoU đạt được phải gần sát mục tiêu delta_iou (do nghiệm giải tích)
        assert abs(row["achieved_scale_delta_iou"] - row["target_delta_iou"]) < 0.08

