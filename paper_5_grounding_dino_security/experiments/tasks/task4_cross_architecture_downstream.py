# -*- coding: utf-8 -*-
"""
Task 4 (Paper 5): Cross-Architecture Benchmark & Black-Box Transfer Matrix
(Grounding DINO-T/B vs. OWLv2 vs. optional YOLO-World +/-NMS vs. RT-DETR Closed-Set)
+ Downstream Cyber-Physical Hazard Alerting & Clear-Corridor AEB Proxies.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import OVAttackSpec
from paper_5_grounding_dino_security.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_5_grounding_dino_security.core.downstream_proxies import evaluate_hazard_and_aeb_proxies
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    evaluate_detector_on_batch,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    model_list = (
        ["grounding_dino_tiny", "owlv2_base", "rtdetr_r18"]
        if cfg.tiny_offline
        else list(cfg.models.cross_arch_models)
    )
    if cfg.models.optional_yolo_world_weights and not cfg.tiny_offline:
        model_list.append(cfg.models.optional_yolo_world_weights)

    regime = "mixed_pos_neg"
    seed = cfg.attack.seeds[0]
    loaded: Dict[str, Any] = {}
    adv_batches: Dict[str, torch.Tensor] = {}
    cross_arch_rows: List[Dict[str, Any]] = []

    for alias in model_list:
        adapter, bundle = build_detector_and_data(cfg, model_alias=alias)
        clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
        if adapter.family == "yolo_world":
            # Đối chiếu YOLO-World với cả 2 chế độ +NMS và Pre-NMS trên ảnh đối kháng từ model chính
            adv_b = adv_batches.get(next(iter(adv_batches), ""), clean_b)
        else:
            spec = OVAttackSpec(
                attack_name="lgs_fab" if adapter.family == "grounding_dino" else "tog_fabrication",
                epsilon=cfg.attack.epsilon,
                alpha=cfg.attack.alpha,
                steps=cfg.attack.pgd_steps,
                seed=seed,
                k_bg_encoder=cfg.attack.k_bg_encoder,
            )
            adv_b, _ = get_or_generate_ov_adv_batch(
                cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec
            )

        ev = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, adv_b, bundle.vocabulary, regime)
        loaded[adapter.model_tag] = (adapter, bundle)
        adv_batches[adapter.model_tag] = adv_b

        hazards, aebs, clear_corr = [], [], 0
        for sample, det in zip(bundle.eval_samples, ev["detections"]):
            dp = evaluate_hazard_and_aeb_proxies(
                det.boxes_xyxy,
                det.labels,
                sample.negative_phrases,
                sample.gt_boxes_xyxy,
                corridor_x_bounds=(cfg.evaluation.aeb_corridor_x_bounds[0], cfg.evaluation.aeb_corridor_x_bounds[1]),
                corridor_y_min=cfg.evaluation.aeb_corridor_y_min,
            )
            hazards.append(dp["false_hazard_triggered"])
            if dp["is_clear_corridor"]:
                clear_corr += 1
                aebs.append(dp["false_aeb_triggered"])

        cross_arch_rows.append({
            "model_tag": adapter.model_tag,
            "family": adapter.family,
            "has_bidirectional_enhancer": bool(adapter.has_bidirectional_enhancer),
            "phantom_mean": float(np.mean([r["total_phantoms"] for r in ev["per_image"]])),
            "asr_1_pct": 100.0 * float(np.mean([r["is_asr_1"] for r in ev["per_image"]])),
            "map_50": float(ev["map_50"]),
            "false_hazard_rate_pct": 100.0 * float(np.mean(hazards)) if hazards else 0.0,
            "false_aeb_rate_pct": 100.0 * float(np.mean(aebs)) if aebs else 0.0,
            "n_clear_corridor_scenes": int(clear_corr),
        })

    # Ma trận chuyển giao hộp đen M x M
    transfer_matrix: List[Dict[str, Any]] = []
    tags = list(loaded.keys())
    for src in tags:
        src_adv = adv_batches[src]
        for tgt in tags:
            t_adapter, t_bundle = loaded[tgt]
            ev_tr = evaluate_detector_on_batch(
                cfg, t_adapter, t_bundle.eval_samples, src_adv, t_bundle.vocabulary, regime
            )
            transfer_matrix.append({
                "source_model": src,
                "target_model": tgt,
                "is_whitebox": bool(src == tgt),
                "asr_1_pct": 100.0 * float(np.mean([r["is_asr_1"] for r in ev_tr["per_image"]])),
                "phantom_mean": float(np.mean([r["total_phantoms"] for r in ev_tr["per_image"]])),
            })

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task4_cross_architecture_downstream",
        "cross_arch_rows": cross_arch_rows,
        "transfer_matrix": transfer_matrix,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task4_cross_architecture_downstream.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 4: Cross-Architecture & Downstream Proxies")
    run_task(config_from_args(parser.parse_args()))
