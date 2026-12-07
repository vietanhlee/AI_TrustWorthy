# -*- coding: utf-8 -*-
"""Kiểm thử 10+ họ tấn công PGD, 9 phòng thủ HHG, Downstream Proxies và Thư viện thống kê 12 mô-đun."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import (
    ATTACK_REGISTRY,
    AttackRunSpec,
    generate_adversarial_sample,
)
from paper_4_clip_siglip_paradox.core.adv_cache import AdversarialCacheManager
from paper_4_clip_siglip_paradox.core.downstream_proxies import (
    evaluate_content_moderation_proxy,
    evaluate_rag_poisoning_proxy,
)
from paper_4_clip_siglip_paradox.defenses.hubness_guardrail import (
    HypersphericalHubnessGuardrail,
    apply_posthoc_softmax,
    apply_temperature_scaling_sigmoid,
    apply_threshold_elevation,
    apply_topk_cap,
    predict_multicrop_tta,
    preprocess_bit_depth_defense,
    preprocess_gaussian_blur_defense,
    preprocess_jpeg_defense,
)
from paper_4_clip_siglip_paradox.utils.stats import (
    benjamini_hochberg_adjust,
    bootstrap_ci_95,
    compute_cliffs_delta,
    compute_detector_roc_metrics,
    compute_ece_and_brier,
    compute_icc_2_1,
    cross_objective_ranking_inversion,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    image_grouped_incremental_r2,
    paired_diff_test,
    paired_tost_equivalence,
    repeated_measures_anova_2x2,
    repeated_measures_anova_2x2x2,
    two_tier_multiseed_inference,
    wilson_score_interval,
)


@pytest.mark.parametrize("attack_name", list(ATTACK_REGISTRY))
def test_all_attacks_respect_linf_budget_and_domain(tiny_adapters, synthetic_bundle, attack_name: str):
    adapter = tiny_adapters["siglip"]
    text_embeds, _ = adapter.encode_text(synthetic_bundle.prompts)
    sample = synthetic_bundle.eval_samples[0]
    eps = 16.0 / 255.0
    spec = AttackRunSpec(
        attack_name=attack_name,
        epsilon=eps,
        alpha=4.0 / 255.0,
        steps=2,
        seed=42,
        k_concepts=3,
    )
    x_adv, meta = generate_adversarial_sample(adapter, sample, text_embeds, spec)
    assert x_adv.shape == sample.image_tensor.shape
    assert float(x_adv.min()) >= -1e-6 and float(x_adv.max()) <= 1.0 + 1e-6
    if attack_name not in ("gaussian_noise", "random_patch_mask"):
        linf = float(torch.max(torch.abs(x_adv - sample.image_tensor)).item())
        assert linf <= eps + 1e-5
        assert linf > 0.0
    assert isinstance(meta, dict)


def test_zero_collision_cache_and_sha256_tamper_detection(tmp_path):
    mgr = AdversarialCacheManager(tmp_path / "cache")
    k1 = mgr.build_cache_key("siglip_b16", "mcf", 16 / 255, 15, 42, 10)
    k2 = mgr.build_cache_key("siglip_b16", "mcf", 16 / 255, 15, 42, 20)
    k3 = mgr.build_cache_key("clip_b16", "mcf", 16 / 255, 15, 42, 10)
    assert len({k1, k2, k3}) == 3

    tensor = torch.rand(2, 3, 16, 16)
    mgr.save(k1, [1, 2], tensor, {"test": True})
    ids, loaded, _ = mgr.load(k1, verify_sha256=True)
    assert ids == [1, 2]
    assert torch.allclose(loaded, tensor, atol=1e-5)

    # Giả lập hỏng file -> bắt buộc ném RuntimeError SHA-256
    npz_path = tmp_path / "cache" / f"{k1}.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"corrupt")
    with pytest.raises(RuntimeError):
        mgr.load(k1, verify_sha256=True)


def test_hhg_defense_baselines_and_downstream_proxies(tiny_adapters, synthetic_bundle):
    adapter = tiny_adapters["siglip"]
    text_embeds, _ = adapter.encode_text(synthetic_bundle.prompts)
    t_np = text_embeds.cpu().numpy()
    t_sim = np.matmul(t_np, t_np.T)

    cal_logits = np.random.default_rng(1).normal(-2.0, 0.3, size=(12, len(synthetic_bundle.prompts)))
    cal_probs = 1.0 / (1.0 + np.exp(-cal_logits))
    cal_embeds = np.random.default_rng(2).normal(0.0, 1.0, size=(12, t_np.shape[1]))
    cal_embeds /= np.linalg.norm(cal_embeds, axis=-1, keepdims=True)

    hhg = HypersphericalHubnessGuardrail(target_fpr=0.05, activation_threshold=0.5)
    hhg.fit_calibration(cal_logits, cal_probs, cal_embeds, t_np)

    # Mẫu bão khái niệm ma cực mạnh -> HHG phải gắn cờ & cắt giảm mạnh số khái niệm active
    flood_logits = np.full(len(synthetic_bundle.prompts), 3.0)
    flood_probs = 1.0 / (1.0 + np.exp(-flood_logits))
    mitigated, diag = hhg.mitigate_probs(flood_logits, flood_probs, t_sim, topk_cap=2)
    assert diag["flagged"] == 1.0
    assert int(np.sum(mitigated >= 0.5)) < int(np.sum(flood_probs >= 0.5))

    # Kiểm tra các baseline hậu xử lý & tiền xử lý
    assert abs(float(np.sum(apply_posthoc_softmax(flood_logits))) - 1.0) < 1e-6
    assert np.all(apply_temperature_scaling_sigmoid(flood_logits, 2.0) <= flood_probs + 1e-6)
    assert int(np.sum(apply_topk_cap(flood_probs, k=3) > 0)) == 3
    assert int(np.sum(apply_threshold_elevation(np.array([0.4, 0.7, 0.9]), 0.85) > 0)) == 1

    img = synthetic_bundle.eval_samples[0].image_tensor
    assert preprocess_jpeg_defense(img, 75).shape == img.shape
    assert preprocess_gaussian_blur_defense(img, 1.0).shape == img.shape
    assert preprocess_bit_depth_defense(img, 4).shape == img.shape
    ml, mp = predict_multicrop_tta(adapter, img, text_embeds, num_crops=2)
    assert ml.shape == (len(synthetic_bundle.prompts),) and mp.shape == ml.shape

    mod = evaluate_content_moderation_proxy(np.array([[0.9, 0.8, 0.1]]), [0, 1], [[2]], 0.5)
    assert mod["false_alarm_rate"] == 1.0
    rag = evaluate_rag_poisoning_proxy(np.zeros((3, 4)), np.ones((3, 4)), [[1, 2], [0], [3]], top_k=1)
    assert rag["rag_poison_hit_rate"] == 1.0


def test_all_12_statistical_modules():
    rng = np.random.default_rng(7)
    a = rng.normal(5.0, 0.5, size=20)
    b = rng.normal(1.0, 0.5, size=20)
    lo, hi = bootstrap_ci_95(a, n_boot=300, seed=42)
    assert lo < hi
    w_lo, w_hi = wilson_score_interval(19, 20)
    assert 0.7 < w_lo < w_hi <= 1.0
    pdiff = paired_diff_test(a, b, n_boot=300)
    assert pdiff["is_significant_05"] is True and pdiff["rank_biserial_r"] > 0.8
    assert compute_cliffs_delta(a, b) > 0.8

    holm = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
    fdr = benjamini_hochberg_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
    assert holm["a"] <= holm["b"] <= holm["c"]
    assert fdr["a"] <= fdr["b"] <= fdr["c"]

    mcn = exact_mcnemar_test([0] * 15, [1] * 12 + [0] * 3)
    assert mcn["is_significant_05"] is True

    tt = two_tier_multiseed_inference({42: a, 100: a + 0.05, 2024: a - 0.05}, b, n_boot=200)
    assert tt["tier2b_inter_seed_consistency"]["icc_2_1"] > 0.9
    assert compute_icc_2_1(np.column_stack([a, a + 0.01])) > 0.95

    an2 = repeated_measures_anova_2x2(b, b + 3.0, b + 0.2, b + 5.0, n_boot=200)
    assert an2["main_FactorA"]["partial_eta_sq"] > 0.8

    cells3 = {
        "000": b, "100": b + 3.0, "010": b + 1.5, "001": b + 0.2,
        "110": b + 5.0, "101": b + 3.3, "011": b + 1.8, "111": b + 6.5,
    }
    an3 = repeated_measures_anova_2x2x2(cells3, n_boot=200)
    assert an3["effects"]["main_M_V"]["partial_eta_sq"] > 0.8

    img_ids = np.repeat(np.arange(10), 3)
    xm = rng.normal(0.0, 1.0, size=30)
    xr = 0.7 * xm + rng.normal(0.0, 0.3, size=30)
    y = 2.0 * xm + rng.normal(0.0, 0.2, size=30)
    reg = image_grouped_incremental_r2(img_ids, y, xm, xr, n_splits=5)
    assert reg["vif"] > 1.2 and reg["r2_cv_memory_linear"] > 0.7

    inv = cross_objective_ranking_inversion(
        [
            {"attack": "a", "tel": 80.0, "sev": 10.0},
            {"attack": "b", "tel": 30.0, "sev": 50.0},
            {"attack": "c", "tel": 60.0, "sev": 20.0},
        ],
        telemetry_key="tel",
        severity_key="sev",
        margin_threshold=2.0,
    )
    assert inv["inversion_rate_pct"] == 100.0

    tost = paired_tost_equivalence(np.full(20, 10.0), np.full(20, 10.1), delta_ms=1.0)
    assert tost["is_equivalent"] is True

    ece = compute_ece_and_brier([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0])
    assert 0.0 <= ece["ece"] <= 1.0 and 0.0 <= ece["brier"] <= 1.0
    roc = compute_detector_roc_metrics(rng.normal(0.0, 0.5, 30), rng.normal(3.0, 0.5, 30), n_boot=50)
    assert roc["auroc"] > 0.95
