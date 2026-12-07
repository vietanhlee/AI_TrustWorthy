# -*- coding: utf-8 -*-
"""Kiểm thử 13 biến thể tấn công open-vocab, 9+ phòng thủ RTC-SSQD, Geometry & Downstream Proxies."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import (
    OV_ATTACK_REGISTRY,
    OVAttackSpec,
    generate_open_vocab_adversarial,
)
from paper_5_grounding_dino_security.core.adapters import DecodedDetections
from paper_5_grounding_dino_security.core.adv_cache import AdversarialCacheManager
from paper_5_grounding_dino_security.core.dataset_loader import build_prompt_phrases_for_regime
from paper_5_grounding_dino_security.core.downstream_proxies import evaluate_hazard_and_aeb_proxies
from paper_5_grounding_dino_security.core.geometry_telemetry import compute_concentric_phantom_geometry
from paper_5_grounding_dino_security.defenses.rtc_ssqd_filter import (
    apply_containment_nms,
    apply_dbscan_clustering,
    apply_diou_nms,
    apply_iou_nms,
    apply_pure_sqd_filter,
    apply_rtc_gate,
    apply_rtc_ssqd,
    apply_soft_nms,
    apply_ssqd_filter,
    apply_threshold_elevation,
    calibrate_rtc_gate_from_clean,
    preprocess_bit_depth_defense,
    preprocess_gaussian_blur_defense,
    preprocess_jpeg_defense,
)


@pytest.mark.parametrize("attack_name", list(OV_ATTACK_REGISTRY))
def test_all_open_vocab_attacks_gradient_and_linf_budget(tiny_detectors, synthetic_ov_bundle, attack_name: str):
    adapter = tiny_detectors["grounding_dino"]
    sample = synthetic_ov_bundle.eval_samples[0]
    phrases = build_prompt_phrases_for_regime(sample, synthetic_ov_bundle.vocabulary, "mixed_pos_neg")
    eps = 16.0 / 255.0
    spec = OVAttackSpec(
        attack_name=attack_name,
        epsilon=eps,
        alpha=4.0 / 255.0,
        steps=2,
        seed=42,
        k_bg_encoder=8,
        k_dec_queries=6,
    )
    x_adv, meta = generate_open_vocab_adversarial(adapter, sample, phrases, spec)
    assert x_adv.shape == sample.image_tensor.shape
    assert float(x_adv.min()) >= -1e-6 and float(x_adv.max()) <= 1.0 + 1e-6
    if attack_name != "gaussian_noise":
        linf = float(torch.max(torch.abs(x_adv - sample.image_tensor)).item())
        assert 0.0 < linf <= eps + 1e-5
    assert isinstance(meta, dict)


def test_rtc_ssqd_and_all_spatial_defenses_on_concentric_phantoms(synthetic_ov_bundle):
    # Tạo 4 box đồng tâm có IoU thấp (hộp nhỏ lồng trong hộp lớn) + 1 box có M_T lệch mạnh T_raw
    det = DecodedDetections(
        boxes_xyxy=np.array([
            [0.30, 0.30, 0.70, 0.70],
            [0.42, 0.42, 0.58, 0.58],  # lồng bên trong hộp 0 -> IoU thấp (<0.20) nhưng IoMin = 1.0!
            [0.44, 0.44, 0.56, 0.56],
            [0.10, 0.10, 0.20, 0.20],  # hộp rời rạc nhưng có raw_text_score rất thấp (ô nhiễm M_T!)
        ], dtype=np.float64),
        scores=np.array([0.90, 0.85, 0.80, 0.88], dtype=np.float64),
        raw_text_scores=np.array([0.85, 0.80, 0.78, 0.05], dtype=np.float64),
        labels=["knife", "knife", "knife", "knife"],
        phrase_ids=np.array([0, 0, 0, 0], dtype=np.int64),
        query_anchor_indices=np.array([10, 20, 30, 40], dtype=np.int64),
    )

    geom = compute_concentric_phantom_geometry(det.boxes_xyxy[:3])
    assert geom["frac_low_iou_lt_025"] > 0.3
    assert geom["frac_high_iomin_ge_065"] == 1.0

    # IoU-NMS giữ lại nhiều hộp đồng tâm, trong khi RTC-SSQD loại cả hộp ô nhiễm M_T lẫn hộp đồng tâm!
    post_iou = apply_iou_nms(det, iou_thresh=0.50)
    post_rtc_only = apply_rtc_gate(det, max_discrepancy=0.20, min_raw_score=0.25)
    post_rtc_ssqd = apply_rtc_ssqd(det, max_discrepancy=0.20, min_raw_score=0.25, center_dist_thresh=0.12, iomin_thresh=0.65)
    assert post_rtc_only.scores.size == 3  # Đã loại đúng hộp #3 (ô nhiễm M_T)
    assert post_rtc_ssqd.scores.size == 1  # Đã gom sạch cụm đồng tâm còn đúng 1 box
    assert post_rtc_ssqd.scores.size < post_iou.scores.size

    # Kiểm tra toàn bộ baselines khác chạy sạch không lỗi
    assert apply_ssqd_filter(det).scores.size <= det.scores.size
    assert apply_soft_nms(det).scores.size <= det.scores.size
    assert apply_diou_nms(det).scores.size <= det.scores.size
    assert apply_containment_nms(det).scores.size <= det.scores.size
    assert apply_pure_sqd_filter(det).scores.size <= det.scores.size
    assert apply_dbscan_clustering(det).scores.size <= det.scores.size
    assert apply_threshold_elevation(det, 0.86).scores.size == 2

    img = synthetic_ov_bundle.eval_samples[0].image_tensor
    assert preprocess_jpeg_defense(img, 75).shape == img.shape
    assert preprocess_gaussian_blur_defense(img, 1.0).shape == img.shape
    assert preprocess_bit_depth_defense(img, 5).shape == img.shape

    dp = evaluate_hazard_and_aeb_proxies(
        det.boxes_xyxy, det.labels, ["knife"], np.array([[0.01, 0.01, 0.10, 0.10]])
    )
    assert dp["false_hazard_triggered"] == 1 and dp["false_aeb_triggered"] == 1


def test_p5_zero_collision_cache_integrity(tmp_path):
    mgr = AdversarialCacheManager(tmp_path / "cache")
    k1 = mgr.build_cache_key("gd_tiny", "lgs_fab", "mixed", 16 / 255, 10, 42)
    k2 = mgr.build_cache_key("gd_tiny", "lgs_fab", "pure_negative", 16 / 255, 10, 42)
    assert k1 != k2
    t = torch.rand(2, 3, 32, 32)
    mgr.save(k1, [10, 11], t, {"ok": True})
    ids, loaded, _ = mgr.load(k1, verify_sha256=True)
    assert ids == [10, 11] and torch.allclose(loaded, t, atol=1e-5)


def test_rtc_quantile_calibration_preserves_clean_with_systematic_baseline_shift():
    """Giả lập Grounding DINO thật có độ lệch nền M_T vs T_raw ~ 0.30 trên ảnh sạch -> RTC vẫn bảo toàn >= 90%."""
    rng = np.random.default_rng(123)
    clean_dets = []
    for _ in range(15):
        s_mt = rng.uniform(0.65, 0.90, size=4)
        s_raw = np.clip(s_mt - rng.uniform(0.22, 0.34, size=4), 0.25, 0.85)
        clean_dets.append(
            DecodedDetections(
                boxes_xyxy=np.tile(np.array([[0.2, 0.2, 0.5, 0.5]]), (4, 1)),
                scores=s_mt,
                raw_text_scores=s_raw,
                labels=["person"] * 4,
                phrase_ids=np.zeros(4, dtype=np.int64),
                query_anchor_indices=np.arange(4, dtype=np.int64),
            )
        )

    cal = calibrate_rtc_gate_from_clean(clean_dets, max_clean_drop_rate=0.05)
    kept_total = sum(
        apply_rtc_gate(d, max_discrepancy=cal.max_discrepancy, min_raw_score=cal.min_raw_score).scores.size
        for d in clean_dets
    )
    assert kept_total / (15 * 4) >= 0.90

    # Phantom bị ô nhiễm M_T nặng (M_T=0.92 nhưng T_raw=0.02) vẫn bị cổng RTC hiệu chuẩn chặn đứng!
    adv_det = DecodedDetections(
        boxes_xyxy=np.array([[0.3, 0.3, 0.6, 0.6]]),
        scores=np.array([0.92]),
        raw_text_scores=np.array([0.02]),
        labels=["knife"],
        phrase_ids=np.array([0], dtype=np.int64),
        query_anchor_indices=np.array([5], dtype=np.int64),
    )
    filtered = apply_rtc_gate(adv_det, max_discrepancy=cal.max_discrepancy, min_raw_score=cal.min_raw_score)
    assert filtered.scores.size == 0

