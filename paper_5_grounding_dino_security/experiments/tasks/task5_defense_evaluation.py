# -*- coding: utf-8 -*-
"""
Task 5 (Paper 5): Benchmark 9 chế độ phòng thủ (`RTC-SSQD` + `RTC-only` + `SSQD-only` + 8 Baselines)
+ Adaptive `RTC-DC` Evasion Limits + Exact McNemar & Holm-Bonferroni.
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
from paper_5_grounding_dino_security.core.adapters import DecodedDetections
from paper_5_grounding_dino_security.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_5_grounding_dino_security.core.matcher import match_open_vocab_detections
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
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    evaluate_detector_on_batch,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json
from paper_5_grounding_dino_security.utils.stats import (
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_diff_test,
)


def _score_dets(cfg: ExperimentConfig, dets: List[DecodedDetections], samples: List[Any]) -> Dict[str, np.ndarray]:
    phs, f1s, a1s, a10s = [], [], [], []
    for det, s in zip(dets, samples):
        m = match_open_vocab_detections(
            det.boxes_xyxy, det.scores, det.labels,
            s.gt_boxes_xyxy, s.gt_labels,
            negative_phrases=s.negative_phrases,
            iou_thresh=cfg.defense.iou_match_threshold,
            phantom_iou_max=cfg.defense.phantom_iou_max,
        )
        phs.append(float(m["total_phantoms"]))
        f1s.append(float(m["f1"]))
        a1s.append(int(m["is_asr_1"]))
        a10s.append(int(m["is_asr_10"]))
    return {
        "phantoms": np.asarray(phs, dtype=np.float64),
        "f1": np.asarray(f1s, dtype=np.float64),
        "asr1": np.asarray(a1s, dtype=np.int64),
        "asr10": np.asarray(a10s, dtype=np.int64),
    }


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    regime = "mixed_pos_neg"
    clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    clean_ev = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, clean_b, bundle.vocabulary, regime)
    seed = cfg.attack.seeds[0]

    spec_lgs = OVAttackSpec(
        attack_name="lgs_fab",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=seed,
        k_bg_encoder=cfg.attack.k_bg_encoder,
    )
    spec_adapt = OVAttackSpec(
        attack_name="adaptive_rtc_dc",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=seed,
        k_dec_queries=cfg.attack.k_dec_queries,
        adaptive_rtc_weight=cfg.attack.adaptive_rtc_weight,
        adaptive_disp_weight=cfg.attack.adaptive_disp_weight,
        adaptive_min_dist=cfg.attack.adaptive_min_dist,
    )
    lgs_b, _ = get_or_generate_ov_adv_batch(cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec_lgs)
    adapt_b, _ = get_or_generate_ov_adv_batch(cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec_adapt)
    lgs_ev = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, lgs_b, bundle.vocabulary, regime)
    adapt_ev = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, adapt_b, bundle.vocabulary, regime)

    # Hiệu chỉnh cổng RTC hoàn toàn trên calibration pool sạch độc lập (N_cal)
    cal_b = torch.stack([s.image_tensor for s in bundle.cal_samples], dim=0)
    cal_ev = evaluate_detector_on_batch(cfg, adapter, bundle.cal_samples, cal_b, bundle.vocabulary, regime)
    rtc_cal = calibrate_rtc_gate_from_clean(
        cal_ev["detections"],
        max_clean_drop_rate=0.05,
        fallback_max_discrepancy=cfg.defense.rtc_max_discrepancy,
        fallback_min_raw_score=cfg.defense.rtc_min_raw_score,
    )

    post_filters = {
        "none_raw": lambda d: d,
        "rtc_ssqd_proposed": lambda d: apply_rtc_ssqd(
            d,
            max_discrepancy=rtc_cal.max_discrepancy,
            min_raw_score=rtc_cal.min_raw_score,
            center_dist_thresh=cfg.defense.ssqd_center_dist,
            iomin_thresh=cfg.defense.ssqd_iomin_threshold,
        ),
        "ablation_rtc_only": lambda d: apply_rtc_gate(
            d,
            max_discrepancy=rtc_cal.max_discrepancy,
            min_raw_score=rtc_cal.min_raw_score,
        ),
        "ablation_ssqd_only": lambda d: apply_ssqd_filter(
            d,
            center_dist_thresh=cfg.defense.ssqd_center_dist,
            iomin_thresh=cfg.defense.ssqd_iomin_threshold,
        ),
        "per_phrase_iou_nms": lambda d: apply_iou_nms(d, iou_thresh=cfg.defense.nms_iou_threshold, class_agnostic=False),
        "agnostic_iou_nms": lambda d: apply_iou_nms(d, iou_thresh=cfg.defense.nms_iou_threshold, class_agnostic=True),
        "soft_nms": lambda d: apply_soft_nms(d, sigma=cfg.defense.soft_nms_sigma, score_thresh=cfg.defense.box_threshold),
        "diou_nms": lambda d: apply_diou_nms(d, diou_thresh=cfg.defense.nms_iou_threshold),
        "containment_iomin_nms": lambda d: apply_containment_nms(d, iomin_thresh=cfg.defense.ssqd_iomin_threshold),
        "pure_sqd_filter": lambda d: apply_pure_sqd_filter(d, center_dist_thresh=cfg.defense.ssqd_center_dist),
        "dbscan_cluster": lambda d: apply_dbscan_clustering(d, eps=cfg.defense.dbscan_eps),
        "threshold_elevation": lambda d: apply_threshold_elevation(d, elevated_threshold=cfg.defense.elevated_box_threshold),
    }
    preproc_filters = {
        "jpeg_preproc": lambda img: preprocess_jpeg_defense(img, quality=cfg.defense.jpeg_quality),
        "gaussian_blur_preproc": lambda img: preprocess_gaussian_blur_defense(img, sigma=cfg.defense.gaussian_blur_sigma),
        "bit_depth_preproc": lambda img: preprocess_bit_depth_defense(img, bits=cfg.defense.bit_depth),
    }

    defense_rows: List[Dict[str, Any]] = []
    raw_p: Dict[str, float] = {}

    for atk_name, atk_b, atk_ev in (("lgs_fab", lgs_b, lgs_ev), ("adaptive_rtc_dc", adapt_b, adapt_ev)):
        raw_res = _score_dets(cfg, atk_ev["detections"], bundle.eval_samples)
        raw_ph = float(np.mean(raw_res["phantoms"]))

        for d_name, fn in post_filters.items():
            c_res = _score_dets(cfg, [fn(d) for d in clean_ev["detections"]], bundle.eval_samples)
            a_res = _score_dets(cfg, [fn(d) for d in atk_ev["detections"]], bundle.eval_samples)
            post_ph = float(np.mean(a_res["phantoms"]))
            red = (100.0 * (raw_ph - post_ph) / raw_ph) if raw_ph > 1e-9 else 0.0
            pt = paired_diff_test(raw_res["phantoms"], a_res["phantoms"], n_boot=min(2000, cfg.evaluation.bootstrap_replicates))
            mcn = exact_mcnemar_test(raw_res["asr1"], a_res["asr1"])
            raw_p[f"{d_name}__{atk_name}"] = float(pt["p_value"])
            defense_rows.append({
                "defense_name": d_name,
                "attack_name": atk_name,
                "clean_f1": float(np.mean(c_res["f1"])),
                "adv_phantom_mean": post_ph,
                "phantom_reduction_pct": float(red),
                "post_asr_1_pct": 100.0 * float(np.mean(a_res["asr1"])),
                "post_asr_10_pct": 100.0 * float(np.mean(a_res["asr10"])),
                "wilcoxon_p": float(pt["p_value"]),
                "rank_biserial_r": float(pt["rank_biserial_r"]),
                "mcnemar_asr1_p": float(mcn["p_value"]),
            })

        for d_name, pfn in preproc_filters.items():
            c_proc = torch.stack([pfn(clean_b[i]) for i in range(clean_b.shape[0])], dim=0)
            a_proc = torch.stack([pfn(atk_b[i]) for i in range(atk_b.shape[0])], dim=0)
            c_ev_p = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, c_proc, bundle.vocabulary, regime)
            a_ev_p = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, a_proc, bundle.vocabulary, regime)
            c_res = _score_dets(cfg, c_ev_p["detections"], bundle.eval_samples)
            a_res = _score_dets(cfg, a_ev_p["detections"], bundle.eval_samples)
            post_ph = float(np.mean(a_res["phantoms"]))
            red = (100.0 * (raw_ph - post_ph) / raw_ph) if raw_ph > 1e-9 else 0.0
            pt = paired_diff_test(raw_res["phantoms"], a_res["phantoms"], n_boot=min(2000, cfg.evaluation.bootstrap_replicates))
            mcn = exact_mcnemar_test(raw_res["asr1"], a_res["asr1"])
            raw_p[f"{d_name}__{atk_name}"] = float(pt["p_value"])
            defense_rows.append({
                "defense_name": d_name,
                "attack_name": atk_name,
                "clean_f1": float(np.mean(c_res["f1"])),
                "adv_phantom_mean": post_ph,
                "phantom_reduction_pct": float(red),
                "post_asr_1_pct": 100.0 * float(np.mean(a_res["asr1"])),
                "post_asr_10_pct": 100.0 * float(np.mean(a_res["asr10"])),
                "wilcoxon_p": float(pt["p_value"]),
                "rank_biserial_r": float(pt["rank_biserial_r"]),
                "mcnemar_asr1_p": float(mcn["p_value"]),
            })

    holm = holm_bonferroni_adjust(raw_p)
    for row in defense_rows:
        row["p_holm"] = holm[f"{row['defense_name']}__{row['attack_name']}"]

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task5_defense_evaluation",
        "model_tag": adapter.model_tag,
        "rtc_calibration": {
            "max_discrepancy": rtc_cal.max_discrepancy,
            "min_raw_score": rtc_cal.min_raw_score,
            "clean_median_discrepancy": rtc_cal.clean_median_discrepancy,
            "clean_median_raw_score": rtc_cal.clean_median_raw_score,
            "n_cal_detections": rtc_cal.n_cal_detections,
        },
        "defense_rows": defense_rows,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task5_defense_evaluation.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 5: 9-Defense Benchmark & Adaptive Limits")
    run_task(config_from_args(parser.parse_args()))
