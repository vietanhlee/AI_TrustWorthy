# -*- coding: utf-8 -*-
"""Helper chung gọn nhẹ dùng cho các Task 0..9 của Paper 4 (không hardcode, tái sử dụng sạch)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import AttackRunSpec, generate_adversarial_sample
from paper_4_clip_siglip_paradox.core.adapters import VisionLanguageAdapter, load_vlm_adapter
from paper_4_clip_siglip_paradox.core.adv_cache import AdversarialCacheManager
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig
from paper_4_clip_siglip_paradox.core.dataset_loader import DatasetBundle, SceneSample, load_dataset_bundle
from paper_4_clip_siglip_paradox.core.telemetry import (
    compute_concept_flood_metrics,
    compute_normalized_pooling_entropy,
    compute_patch_memory_drift,
    compute_spatial_attention_hit_rate,
)
from paper_4_clip_siglip_paradox.utils.device import resolve_device


def build_adapter_and_data(
    cfg: ExperimentConfig,
    model_alias: str,
) -> Tuple[VisionLanguageAdapter, DatasetBundle, torch.Tensor, Dict[str, torch.Tensor]]:
    """Nạp adapter, dataset theo đúng độ phân giải của model và mã hóa sẵn text bank."""
    device = resolve_device(cfg.device)
    resolved_id = cfg.models.resolve_model_id(model_alias)
    model_tag = cfg.models.get_model_tag(model_alias)
    adapter = load_vlm_adapter(
        model_alias_or_id=model_alias,
        resolved_id=resolved_id,
        model_tag=model_tag,
        device=device,
        tiny_offline=cfg.tiny_offline,
        tiny_image_size=cfg.models.tiny_offline_image_size,
    )
    bundle = load_dataset_bundle(cfg, image_size=adapter.image_size)
    text_embeds, text_tokens = adapter.encode_text(bundle.prompts)
    return adapter, bundle, text_embeds, text_tokens


def get_or_generate_adv_batch(
    cfg: ExperimentConfig,
    adapter: VisionLanguageAdapter,
    samples: Sequence[SceneSample],
    text_embeds: torch.Tensor,
    spec: AttackRunSpec,
    extra_tag: str = "",
    hhg_ref_stats: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, str]:
    """Tải mẫu đối kháng từ SHA-256 cache nếu tồn tại; ngược lại sinh mới và lưu cache."""
    cache_mgr = AdversarialCacheManager(cfg.paths.cache_dir)
    key = cache_mgr.build_cache_key(
        model_tag=adapter.model_tag,
        attack_name=spec.attack_name,
        epsilon=spec.epsilon,
        pgd_steps=spec.steps,
        seed=spec.seed,
        k_concepts=spec.k_concepts,
        extra_tag=f"{extra_tag}_n{len(samples)}_sz{adapter.image_size}",
    )
    img_ids = [s.image_id for s in samples]
    if cache_mgr.exists(key):
        cached_ids, cached_adv, _ = cache_mgr.load(key, verify_sha256=True)
        if cached_ids == img_ids:
            return cached_adv, key

    adv_list: List[torch.Tensor] = []
    for sample in samples:
        x_adv, _ = generate_adversarial_sample(
            adapter=adapter,
            sample=sample,
            text_embeds=text_embeds,
            spec=spec,
            hhg_ref_stats=hhg_ref_stats,
        )
        adv_list.append(x_adv)
    adv_batch = torch.stack(adv_list, dim=0)
    cache_mgr.save(
        key=key,
        image_ids=img_ids,
        adv_tensors=adv_batch,
        metadata={
            "model_tag": adapter.model_tag,
            "model_id": adapter.model_id,
            "attack_name": spec.attack_name,
            "epsilon": spec.epsilon,
            "steps": spec.steps,
            "seed": spec.seed,
            "k_concepts": spec.k_concepts,
        },
    )
    return adv_batch, key


@torch.no_grad()
def evaluate_images_on_adapter(
    adapter: VisionLanguageAdapter,
    samples: Sequence[SceneSample],
    images_batch: torch.Tensor,
    text_embeds: torch.Tensor,
    norm_mode: str = "native",
    activation_threshold: float = 0.50,
    clean_cache_comps: Optional[List[Any]] = None,
    clean_probs_list: Optional[List[np.ndarray]] = None,
    bias_shift: float = 0.0,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ toàn bộ chỉ số flooding, accuracy, calibration và telemetry từng ảnh."""
    per_image: List[Dict[str, Any]] = []
    logits_all: List[np.ndarray] = []
    probs_all: List[np.ndarray] = []
    embeds_all: List[np.ndarray] = []
    comps_all: List[Any] = []

    for idx, sample in enumerate(samples):
        img = images_batch[idx : idx + 1]
        comp = adapter.extract_vision_components(img, return_grad=False)
        logits = adapter.compute_logits(comp.global_embed, text_embeds)[0]
        probs = adapter.score_concepts(logits.unsqueeze(0), norm_mode=norm_mode, bias_shift=bias_shift)[0]
        l_np = logits.cpu().numpy()
        p_np = probs.cpu().numpy()
        e_np = comp.global_embed[0].cpu().numpy()

        clean_p = clean_probs_list[idx] if clean_probs_list is not None else None
        flood = compute_concept_flood_metrics(
            probs=p_np,
            logits=l_np,
            present_ids=sample.present_class_ids,
            absent_ids=sample.absent_class_ids,
            primary_id=sample.primary_class_id,
            clean_probs=clean_p,
            threshold=activation_threshold,
        )
        hit_rate = compute_spatial_attention_hit_rate(comp.pooling_attn_weights, comp.grid_hw, sample.gt_boxes_xyxy)
        entropy = compute_normalized_pooling_entropy(comp.pooling_attn_weights)
        patch_drift = (
            compute_patch_memory_drift(clean_cache_comps[idx].pre_pool_tokens, comp.pre_pool_tokens)
            if clean_cache_comps is not None
            else 0.0
        )
        global_drift = (
            float(1.0 - torch.nn.functional.cosine_similarity(clean_cache_comps[idx].global_embed, comp.global_embed).item())
            if clean_cache_comps is not None
            else 0.0
        )

        row = {
            "image_id": sample.image_id,
            **flood,
            "spatial_hit_rate": hit_rate if np.isfinite(hit_rate) else 0.0,
            "pooling_entropy": entropy if np.isfinite(entropy) else 0.0,
            "patch_memory_drift": patch_drift,
            "global_embed_drift": global_drift,
        }
        per_image.append(row)
        logits_all.append(l_np)
        probs_all.append(p_np)
        embeds_all.append(e_np)
        comps_all.append(comp)

    return {
        "per_image": per_image,
        "logits": np.stack(logits_all, axis=0),
        "probs": np.stack(probs_all, axis=0),
        "embeds": np.stack(embeds_all, axis=0),
        "comps": comps_all,
    }
