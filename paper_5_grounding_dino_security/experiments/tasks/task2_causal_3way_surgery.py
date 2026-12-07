# -*- coding: utf-8 -*-
"""
Task 2 (Paper 5): Phẫu thuật nhân quả 3 chiều 2x2x2 (M_V x M_T x Q) trên Grounding DINO
cô lập Visual-to-Text Contamination (nhánh '010') + 2x2x2 3-Way RM-ANOVA (partial eta_p^2).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import OVAttackSpec
from paper_5_grounding_dino_security.core.causal_3way_surgery import (
    ARM_DESCRIPTIONS,
    CAUSAL_8_ARMS,
    run_2x2x2_causal_interventions,
)
from paper_5_grounding_dino_security.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_5_grounding_dino_security.core.dataset_loader import build_prompt_phrases_for_regime
from paper_5_grounding_dino_security.core.frozen_memory_sensitivity import run_frozen_memory_sensitivity
from paper_5_grounding_dino_security.core.matcher import match_open_vocab_detections
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json
from paper_5_grounding_dino_security.utils.stats import repeated_measures_anova_2x2x2


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    regime = "mixed_pos_neg"
    spec = OVAttackSpec(
        attack_name="lgs_fab",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=cfg.attack.seeds[0],
        k_bg_encoder=cfg.attack.k_bg_encoder,
        k_dec_queries=cfg.attack.k_dec_queries,
    )
    adv_batch, _ = get_or_generate_ov_adv_batch(cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec)

    cell_phantoms: Dict[str, List[float]] = {c: [] for c in CAUSAL_8_ARMS}
    cell_asr1: Dict[str, List[float]] = {c: [] for c in CAUSAL_8_ARMS}
    cell_prec: Dict[str, List[float]] = {c: [] for c in CAUSAL_8_ARMS}
    max_err_logits = 0.0
    max_err_boxes = 0.0
    mv_drifts, mt_drifts, q_turns = [], [], []

    for idx, sample in enumerate(bundle.eval_samples):
        phrases = build_prompt_phrases_for_regime(sample, bundle.vocabulary, regime)
        tok = adapter.tokenize_phrases(phrases)
        res = run_2x2x2_causal_interventions(
            adapter=adapter,
            clean_image=sample.image_tensor,
            adv_image=adv_batch[idx],
            tok=tok,
            box_threshold=cfg.defense.box_threshold,
            max_detections=cfg.defense.max_detections,
        )
        max_err_logits = max(max_err_logits, res["reconstruction_max_abs_err_logits"])
        max_err_boxes = max(max_err_boxes, res["reconstruction_max_abs_err_boxes"])
        mv_drifts.append(res["visual_memory_drift"])
        mt_drifts.append(res["text_contamination_drift"])
        q_turns.append(res["topk_query_turnover"])

        for code in CAUSAL_8_ARMS:
            det = res["arms"][code]["decoded"]
            matched = match_open_vocab_detections(
                det.boxes_xyxy, det.scores, det.labels,
                sample.gt_boxes_xyxy, sample.gt_labels,
                negative_phrases=sample.negative_phrases,
                iou_thresh=cfg.defense.iou_match_threshold,
                phantom_iou_max=cfg.defense.phantom_iou_max,
            )
            cell_phantoms[code].append(float(matched["total_phantoms"]))
            cell_asr1[code].append(float(matched["is_asr_1"]))
            cell_prec[code].append(float(matched["precision"]))

    anova_3way = repeated_measures_anova_2x2x2(
        cell_phantoms,
        factor_names=("M_V", "M_T", "Q"),
        n_boot=cfg.evaluation.bootstrap_replicates,
        seed=cfg.evaluation.bootstrap_seed,
    )
    arm_summary = {
        code: {
            "description": ARM_DESCRIPTIONS[code],
            "phantom_mean": float(np.mean(cell_phantoms[code])),
            "asr_1_pct": 100.0 * float(np.mean(cell_asr1[code])),
            "precision_mean": float(np.mean(cell_prec[code])),
        }
        for code in CAUSAL_8_ARMS
    }

    # Bổ sung RQ3 Frozen-Memory Sensitivity (Slot Perm vs. Phrase Misalignment vs. IoU-Matched Center/Scale)
    rq3_samples = bundle.eval_samples[: min(len(bundle.eval_samples), 3 if cfg.tiny_offline else 50)]
    rq3_runs = []
    for sample in rq3_samples:
        phrases = build_prompt_phrases_for_regime(sample, bundle.vocabulary, regime)
        tok = adapter.tokenize_phrases(phrases)
        rq3_runs.append(
            run_frozen_memory_sensitivity(
                adapter=adapter,
                clean_image=sample.image_tensor,
                tok=tok,
                gt_boxes_xyxy=sample.gt_boxes_xyxy,
                gt_labels=sample.gt_labels,
                negative_phrases=sample.negative_phrases,
                box_threshold=cfg.defense.box_threshold,
                max_detections=cfg.defense.max_detections,
                seed=cfg.attack.seeds[0],
            )
        )
    rq3_summary = {
        "n_images": len(rq3_runs),
        "clean_f1_mean": float(np.mean([r["clean_ref"]["f1"] for r in rq3_runs])),
        "slot_perm_f1_mean": float(np.mean([r["slot_permutation"]["f1"] for r in rq3_runs])),
        "phrase_misalign_f1_mean": float(np.mean([r["phrase_misalignment"]["f1"] for r in rq3_runs])),
        "iou_matched_levels": [
            {
                "target_delta_iou": float(rq3_runs[0]["iou_matched_geometric"][lvl]["target_delta_iou"]),
                "center_f1_mean": float(np.mean([r["iou_matched_geometric"][lvl]["center_f1"] for r in rq3_runs])),
                "scale_f1_mean": float(np.mean([r["iou_matched_geometric"][lvl]["scale_f1"] for r in rq3_runs])),
                "center_vs_scale_gap": float(np.mean([r["iou_matched_geometric"][lvl]["center_vs_scale_f1_gap"] for r in rq3_runs])),
            }
            for lvl in range(len(rq3_runs[0]["iou_matched_geometric"]))
        ] if rq3_runs else [],
    }

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task2_causal_3way_surgery",
        "model_tag": adapter.model_tag,
        "reconstruction_max_abs_err_logits": float(max_err_logits),
        "reconstruction_max_abs_err_boxes": float(max_err_boxes),
        "mean_visual_memory_drift": float(np.mean(mv_drifts)),
        "mean_text_contamination_drift": float(np.mean(mt_drifts)),
        "mean_topk_query_turnover": float(np.mean(q_turns)),
        "arm_summary": arm_summary,
        "anova_3way_phantoms": anova_3way,
        "frozen_memory_rq3_sensitivity": rq3_summary,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task2_causal_3way_surgery.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 2: 2x2x2 3-Way Causal Surgery")
    run_task(config_from_args(parser.parse_args()))
