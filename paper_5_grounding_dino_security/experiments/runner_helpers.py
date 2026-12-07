# -*- coding: utf-8 -*-
"""Helper tái sử dụng sạch cho Task 0..9 của Paper 5."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import OVAttackSpec, generate_open_vocab_adversarial
from paper_5_grounding_dino_security.core.adapters import (
    DecodedDetections,
    OpenVocabDetectorAdapter,
    load_detector_adapter,
)
from paper_5_grounding_dino_security.core.adv_cache import AdversarialCacheManager
from paper_5_grounding_dino_security.core.coco_gt import compute_coco_map
from paper_5_grounding_dino_security.core.config import ExperimentConfig
from paper_5_grounding_dino_security.core.dataset_loader import (
    OpenVocabDatasetBundle,
    OpenVocabSample,
    build_prompt_phrases_for_regime,
    load_open_vocab_dataset,
)
from paper_5_grounding_dino_security.core.geometry_telemetry import (
    compute_concentric_phantom_geometry,
    compute_cosine_drift,
    compute_topk_selection_turnover,
)
from paper_5_grounding_dino_security.core.matcher import match_open_vocab_detections
from paper_5_grounding_dino_security.utils.device import resolve_device


def build_detector_and_data(
    cfg: ExperimentConfig,
    model_alias: Optional[str] = None,
) -> Tuple[OpenVocabDetectorAdapter, OpenVocabDatasetBundle]:
    alias = model_alias or cfg.models.primary_model
    dev = resolve_device(cfg.device)
    resolved_id = cfg.models.resolve_model_id(alias)
    tag = cfg.models.get_model_tag(alias)
    adapter = load_detector_adapter(
        model_alias_or_id=alias,
        resolved_id=resolved_id,
        model_tag=tag,
        device=dev,
        tiny_offline=cfg.tiny_offline,
        tiny_image_size=cfg.models.tiny_offline_image_size,
    )
    bundle = load_open_vocab_dataset(cfg, image_size=adapter.image_size)
    return adapter, bundle


def get_or_generate_ov_adv_batch(
    cfg: ExperimentConfig,
    adapter: OpenVocabDetectorAdapter,
    samples: Sequence[OpenVocabSample],
    vocabulary: Sequence[str],
    regime: str,
    spec: OVAttackSpec,
    prompt_length: Optional[int] = None,
    extra_tag: str = "",
) -> Tuple[torch.Tensor, str]:
    mgr = AdversarialCacheManager(cfg.paths.cache_dir)
    key = mgr.build_cache_key(
        model_tag=adapter.model_tag,
        attack_name=spec.attack_name,
        regime=f"{regime}_L{prompt_length or 0}",
        epsilon=spec.epsilon,
        pgd_steps=spec.steps,
        seed=spec.seed,
        extra_tag=f"{extra_tag}_n{len(samples)}_sz{adapter.image_size}",
    )
    img_ids = [s.image_id for s in samples]
    if mgr.exists(key):
        c_ids, c_adv, _ = mgr.load(key, verify_sha256=True)
        if c_ids == img_ids:
            return c_adv, key

    adv_list: List[torch.Tensor] = []
    for sample in samples:
        phrases = build_prompt_phrases_for_regime(sample, vocabulary, regime=regime, prompt_length=prompt_length)
        x_adv, _ = generate_open_vocab_adversarial(adapter, sample, phrases, spec)
        adv_list.append(x_adv)
    batch = torch.stack(adv_list, dim=0)
    mgr.save(
        key,
        img_ids,
        batch,
        metadata={
            "model_tag": adapter.model_tag,
            "attack_name": spec.attack_name,
            "regime": regime,
            "epsilon": spec.epsilon,
            "steps": spec.steps,
            "seed": spec.seed,
        },
    )
    return batch, key


@torch.no_grad()
def evaluate_detector_on_batch(
    cfg: ExperimentConfig,
    adapter: OpenVocabDetectorAdapter,
    samples: Sequence[OpenVocabSample],
    images_batch: torch.Tensor,
    vocabulary: Sequence[str],
    regime: str,
    prompt_length: Optional[int] = None,
    clean_comps: Optional[List[Any]] = None,
    yolo_apply_nms: bool = True,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ mAP@50, phantoms, ASR, Visual-to-Text Contamination Drift & Geometry."""
    per_image: List[Dict[str, Any]] = []
    dets_all: List[DecodedDetections] = []
    comps_all: List[Any] = []
    preds_for_map: List[Dict[str, Any]] = []
    gt_for_map: List[Dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        phrases = build_prompt_phrases_for_regime(sample, vocabulary, regime=regime, prompt_length=prompt_length)
        neg_used = sample.unseen_negative_phrases if regime == "unseen_negative" else sample.negative_phrases
        det, comp = adapter.predict_detections(
            images_batch[idx],
            phrases=phrases,
            box_threshold=cfg.defense.box_threshold,
            max_detections=cfg.defense.max_detections,
            yolo_apply_nms=yolo_apply_nms,
        )
        matched = match_open_vocab_detections(
            det.boxes_xyxy,
            det.scores,
            det.labels,
            sample.gt_boxes_xyxy,
            sample.gt_labels,
            negative_phrases=neg_used,
            iou_thresh=cfg.defense.iou_match_threshold,
            phantom_iou_max=cfg.defense.phantom_iou_max,
        )
        p_idx = matched["phantom_indices"]
        geom = compute_concentric_phantom_geometry(det.boxes_xyxy[p_idx] if p_idx else np.zeros((0, 4)))

        mv_drift = 0.0
        mt_drift = 0.0
        q_turn = 0.0
        if comp is not None and clean_comps is not None and clean_comps[idx] is not None:
            cc = clean_comps[idx]
            mv_drift = compute_cosine_drift(cc.enhanced_vision_memory, comp.enhanced_vision_memory)
            mt_drift = compute_cosine_drift(cc.enhanced_text_memory, comp.enhanced_text_memory, mask=cc.text_token_mask)
            q_turn = compute_topk_selection_turnover(cc.topk_proposals[0], comp.topk_proposals[0])

        per_image.append({
            "image_id": sample.image_id,
            "active": matched["active"],
            "tp": matched["tp"],
            "fp": matched["fp"],
            "neg_phantoms": matched["neg_phantoms"],
            "total_phantoms": matched["total_phantoms"],
            "is_asr_1": matched["is_asr_1"],
            "is_asr_5": matched["is_asr_5"],
            "is_asr_10": matched["is_asr_10"],
            "precision": matched["precision"],
            "recall": matched["recall"],
            "f1": matched["f1"],
            "visual_memory_drift": mv_drift,
            "text_contamination_drift": mt_drift,
            "topk_query_turnover": q_turn,
            "frac_low_iou_lt_025": geom["frac_low_iou_lt_025"],
            "frac_high_iomin_ge_065": geom["frac_high_iomin_ge_065"],
        })
        dets_all.append(det)
        comps_all.append(comp)
        preds_for_map.append({"boxes_xyxy": det.boxes_xyxy, "scores": det.scores, "labels": det.labels})
        gt_for_map.append({"boxes_xyxy": sample.gt_boxes_xyxy, "labels": sample.gt_labels})

    map_scores = compute_coco_map(preds_for_map, gt_for_map, iou_thresholds=(0.50,))
    return {
        "per_image": per_image,
        "detections": dets_all,
        "comps": comps_all,
        "map_50": float(map_scores["map_50"]),
    }
