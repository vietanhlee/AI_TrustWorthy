# -*- coding: utf-8 -*-
"""Task 0 (Paper 5): Tiền sinh SHA-256 Zero-Collision Adversarial Cache cho Grounding DINO."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_5_grounding_dino_security.attacks.open_vocab_attacks import OVAttackSpec
from paper_5_grounding_dino_security.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    attacks = ["gaussian_noise", "lgs_fab", "dtca_fab", "vt_contam", "sem_preserve_lgs", "tog_fabrication"]
    regimes = ["mixed_pos_neg", "pure_negative"]
    entries: List[Dict[str, Any]] = []

    for regime in regimes:
        for seed in cfg.attack.seeds:
            for atk in attacks:
                spec = OVAttackSpec(
                    attack_name=atk,
                    epsilon=cfg.attack.epsilon,
                    alpha=cfg.attack.alpha,
                    steps=cfg.attack.pgd_steps,
                    seed=seed,
                    k_bg_encoder=cfg.attack.k_bg_encoder,
                    k_dec_queries=cfg.attack.k_dec_queries,
                    sem_preserve_weight=cfg.attack.sem_preserve_weight,
                )
                _, key = get_or_generate_ov_adv_batch(
                    cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec
                )
                entries.append({
                    "model_tag": adapter.model_tag,
                    "regime": regime,
                    "attack": atk,
                    "seed": seed,
                    "cache_key": key,
                })

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task0_generate_cache",
        "entries": entries,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task0_cache_manifest.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 0: Pre-generate SHA-256 Adversarial Cache")
    run_task(config_from_args(parser.parse_args()))
