# -*- coding: utf-8 -*-
"""Task 0 (Paper 4): Tiền sinh SHA-256 Zero-Collision Adversarial Cache cho các model chính."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import AttackRunSpec
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.experiments.runner_helpers import build_adapter_and_data, get_or_generate_adv_batch
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Tiền sinh cache cho các tấn công cốt lõi và ghi manifest SHA-256."""
    attacks = ["gaussian_noise", "mcf", "mcf_preserve", "untargeted_infonce", "single_hijack_bce", "attention_scatter"]
    entries: List[Dict[str, Any]] = []

    for model_alias in cfg.models.primary_models:
        adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, model_alias)
        for seed in cfg.attack.seeds:
            for atk in attacks:
                spec = AttackRunSpec(
                    attack_name=atk,
                    epsilon=cfg.attack.epsilon,
                    alpha=cfg.attack.alpha,
                    steps=cfg.attack.pgd_steps,
                    seed=seed,
                    restarts=cfg.attack.pgd_restarts,
                    random_start=cfg.attack.random_start,
                    k_concepts=cfg.attack.default_k_flood,
                    fg_preserve_weight=cfg.attack.fg_preserve_weight,
                )
                _, cache_key = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec)
                entries.append({
                    "model_tag": adapter.model_tag,
                    "attack": atk,
                    "seed": seed,
                    "cache_key": cache_key,
                    "n_images": len(bundle.eval_samples),
                })

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task0_generate_cache",
        "entries": entries,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task0_cache_manifest.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 0: Pre-generate SHA-256 Adversarial Cache")
    run_task(config_from_args(parser.parse_args()))
