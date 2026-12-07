# -*- coding: utf-8 -*-
"""Kiểm thử 5 họ Model Adapters (CLIP, SigLIP, SigLIP 2, ALIGN, BLIP) & Phẫu thuật nhân quả 2x2."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from paper_4_clip_siglip_paradox.core.adapters import calibrate_sigmoid_bias_for_target_fpr
from paper_4_clip_siglip_paradox.core.causal_pooling_surgery import POOLING_ARMS, run_2x2_pooling_interventions


@pytest.mark.parametrize("family_key", ["clip", "siglip", "siglip2", "align", "blip"])
def test_all_five_model_families_forward_and_scoring(tiny_adapters, synthetic_bundle, family_key: str):
    adapter = tiny_adapters[family_key]
    text_embeds, text_tokens = adapter.encode_text(synthetic_bundle.prompts)
    assert text_embeds.shape[0] == len(synthetic_bundle.prompts)

    x = synthetic_bundle.eval_samples[0].image_tensor.unsqueeze(0)
    comp = adapter.extract_vision_components(x, return_grad=False)
    assert comp.global_embed.shape == (1, text_embeds.shape[1])
    assert torch.isfinite(comp.global_embed).all()

    logits = adapter.compute_logits(comp.global_embed, text_embeds)
    assert logits.shape == (1, len(synthetic_bundle.prompts))
    p_sm = adapter.score_concepts(logits, norm_mode="softmax")
    p_sg = adapter.score_concepts(logits, norm_mode="sigmoid")
    assert abs(float(p_sm.sum().item()) - 1.0) < 1e-4
    assert bool(((p_sg >= 0.0) & (p_sg <= 1.0)).all())

    if family_key == "blip":
        itm_p = adapter.compute_blip_itm_probs(comp.extra["vision_embeds_full"], text_tokens)
        assert itm_p.shape == (1, len(synthetic_bundle.prompts))
        assert torch.isfinite(itm_p).all()


@pytest.mark.parametrize("family_key", ["clip", "siglip", "siglip2"])
def test_exact_2x2_causal_pooling_reconstruction_and_swap_effect(tiny_adapters, synthetic_bundle, family_key: str):
    adapter = tiny_adapters[family_key]
    text_embeds, _ = adapter.encode_text(synthetic_bundle.prompts)
    clean_x = synthetic_bundle.eval_samples[0].image_tensor.unsqueeze(0)
    adv_x = torch.clamp(clean_x + 0.15 * torch.randn_like(clean_x), 0.0, 1.0)

    res = run_2x2_pooling_interventions(adapter, clean_x, adv_x, text_embeds, norm_mode="native")
    # Sai số tái tạo tuyệt đối ở nhánh clean & attack phải nhỏ hơn 1e-4 so với forward() chuẩn
    assert res["reconstruction_max_abs_err_clean"] < 1e-4
    assert res["reconstruction_max_abs_err_attack"] < 1e-4
    assert set(res["arms"].keys()) == set(POOLING_ARMS)

    # Nhánh memory_only và routing_only phải thực sự khác nhau khi ảnh thay đổi
    diff_mem = float(torch.max(torch.abs(res["arms"]["memory_only"]["embed"] - res["arms"]["clean"]["embed"])).item())
    diff_route = float(torch.max(torch.abs(res["arms"]["routing_only"]["embed"] - res["arms"]["clean"]["embed"])).item())
    assert diff_mem > 1e-5
    assert diff_route > 1e-6


def test_fpr_matched_sigmoid_bias_calibration_fixes_high_positive_clip_logits():
    """Giả lập logits CLIP pretrained thật (~ +22..+26) để xác nhận calibration đưa clean FPR về đúng ~5%."""
    rng = np.random.default_rng(42)
    cal_logits = rng.normal(loc=23.5, scale=1.2, size=(40, 20))
    absent_sets = [list(range(2, 20)) for _ in range(40)]

    # Trước khi hiệu chuẩn, sigmoid(+23.5) = 1.0 (100% false positive!)
    raw_fpr = float(np.mean((1.0 / (1.0 + np.exp(-cal_logits[:, 2:]))) >= 0.5))
    assert raw_fpr > 0.99

    cal = calibrate_sigmoid_bias_for_target_fpr(
        cal_logits=cal_logits,
        cal_absent_sets=absent_sets,
        target_fpr=0.05,
        activation_threshold=0.50,
    )
    assert cal["bias_shift"] < -20.0
    assert 0.02 <= cal["clean_cal_absent_fpr"] <= 0.08

