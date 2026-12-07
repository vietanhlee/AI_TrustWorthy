# -*- coding: utf-8 -*-
"""Task 6 (Paper 5): Edge Latency Profiler, Paired TOST Timing Invariance & Isolated RTC-SSQD Overhead."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import OVAttackSpec
from paper_5_grounding_dino_security.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_5_grounding_dino_security.core.dataset_loader import build_prompt_phrases_for_regime
from paper_5_grounding_dino_security.defenses.rtc_ssqd_filter import apply_rtc_ssqd
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.device import detect_hardware_profile
from paper_5_grounding_dino_security.utils.io_helpers import save_json
from paper_5_grounding_dino_security.utils.stats import paired_tost_equivalence


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    sample0 = bundle.eval_samples[0]
    regime = "mixed_pos_neg"
    phrases = build_prompt_phrases_for_regime(sample0, bundle.vocabulary, regime)

    spec = OVAttackSpec(
        attack_name="lgs_fab",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=cfg.attack.seeds[0],
        k_bg_encoder=cfg.attack.k_bg_encoder,
    )
    adv_b, _ = get_or_generate_ov_adv_batch(cfg, adapter, [sample0], bundle.vocabulary, regime, spec)
    adv0 = adv_b[0]

    clean_ms, adv_ms = [], []
    with torch.no_grad():
        for _ in range(cfg.evaluation.latency_warmup):
            _ = adapter.predict_detections(sample0.image_tensor, phrases, box_threshold=cfg.defense.box_threshold)
        _sync(adapter.device)

        det_sample = None
        for _ in range(cfg.evaluation.latency_runs):
            _sync(adapter.device)
            t0 = time.perf_counter()
            _ = adapter.predict_detections(sample0.image_tensor, phrases, box_threshold=cfg.defense.box_threshold)
            _sync(adapter.device)
            clean_ms.append((time.perf_counter() - t0) * 1000.0)

            _sync(adapter.device)
            t1 = time.perf_counter()
            det_sample, _ = adapter.predict_detections(adv0, phrases, box_threshold=cfg.defense.box_threshold)
            _sync(adapter.device)
            adv_ms.append((time.perf_counter() - t1) * 1000.0)

    tost = paired_tost_equivalence(
        clean_ms, adv_ms, delta_ms=cfg.evaluation.tost_delta_ms, alpha=cfg.evaluation.tost_alpha
    )
    filter_ms = []
    for _ in range(max(20, cfg.evaluation.latency_runs)):
        tf = time.perf_counter()
        _ = apply_rtc_ssqd(
            det_sample,
            max_discrepancy=cfg.defense.rtc_max_discrepancy,
            min_raw_score=cfg.defense.rtc_min_raw_score,
            center_dist_thresh=cfg.defense.ssqd_center_dist,
            iomin_thresh=cfg.defense.ssqd_iomin_threshold,
        )
        filter_ms.append((time.perf_counter() - tf) * 1000.0)

    latency_rows: List[Dict[str, Any]] = [{
        "model_tag": adapter.model_tag,
        "clean_mean_ms": float(tost["mean_a_ms"]),
        "adv_mean_ms": float(tost["mean_b_ms"]),
        "mean_diff_ms": float(tost["mean_diff_ms"]),
        "tost_p_value": float(tost["p_tost"]),
        "is_equivalent": bool(tost["is_equivalent"]),
        "p95_clean_ms": float(tost["p95_a_ms"]),
        "p95_adv_ms": float(tost["p95_b_ms"]),
        "rtc_ssqd_overhead_ms": float(np.mean(filter_ms)),
        "rtc_ssqd_p95_ms": float(np.percentile(filter_ms, 95)),
    }]
    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task6_latency_profiler",
        "hardware": detect_hardware_profile(),
        "latency_rows": latency_rows,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task6_latency_profiler.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 6: Edge Latency & Paired TOST Profiler")
    run_task(config_from_args(parser.parse_args()))
