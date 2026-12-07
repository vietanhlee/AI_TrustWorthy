# -*- coding: utf-8 -*-
"""
Task 1 (Paper 5): Benchmark Open-Vocabulary Negative-Prompt Phantom Flooding trên 3 Prompt Regimes
(positive_only, pure_negative, mixed_pos_neg) x Multi-Seed Two-Tier Stats + Visual-to-Text Contamination.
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
from paper_5_grounding_dino_security.experiments.runner_helpers import (
    build_detector_and_data,
    evaluate_detector_on_batch,
    get_or_generate_ov_adv_batch,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json, save_jsonl
from paper_5_grounding_dino_security.utils.stats import (
    bootstrap_ci_95,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    two_tier_multiseed_inference,
    wilson_score_interval,
)


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)

    regimes = ["mixed_pos_neg", "pure_negative"] if cfg.tiny_offline else ["positive_only", "pure_negative", "mixed_pos_neg"]
    attacks = (
        ["clean", "gaussian_noise", "vt_contam", "lgs_fab", "dtca_fab", "sem_preserve_lgs"]
        if cfg.tiny_offline
        else [
            "clean", "gaussian_noise", "untargeted_pgd", "vis_mem_disrupt", "vt_contam",
            "tog_vanishing", "tog_fabrication", "dag_mislabeling", "daedalus_flood",
            "lgs_fab", "dtca_fab", "sem_preserve_lgs",
        ]
    )

    rows: List[Dict[str, Any]] = []
    raw_p: Dict[str, float] = {}
    two_tier_map: Dict[str, Any] = {}
    per_img_log: List[Dict[str, Any]] = []

    for regime in regimes:
        clean_ev = evaluate_detector_on_batch(cfg, adapter, bundle.eval_samples, clean_batch, bundle.vocabulary, regime)
        clean_ph = np.array([r["total_phantoms"] for r in clean_ev["per_image"]], dtype=np.float64)
        clean_a1 = np.array([r["is_asr_1"] for r in clean_ev["per_image"]], dtype=np.int64)

        for atk in attacks:
            run_seeds = [cfg.attack.seeds[0]] if atk == "clean" else list(cfg.attack.seeds)
            seed_ph: Dict[int, np.ndarray] = {}
            s_asr1, s_asr10, s_map, s_mt, s_mv, s_low_iou, s_high_iomin = [], [], [], [], [], [], []
            last_a1 = clean_a1

            for seed in run_seeds:
                if atk == "clean":
                    ev = clean_ev
                else:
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
                    adv_b, _ = get_or_generate_ov_adv_batch(
                        cfg, adapter, bundle.eval_samples, bundle.vocabulary, regime, spec
                    )
                    ev = evaluate_detector_on_batch(
                        cfg, adapter, bundle.eval_samples, adv_b, bundle.vocabulary, regime, clean_comps=clean_ev["comps"]
                    )

                ph = np.array([r["total_phantoms"] for r in ev["per_image"]], dtype=np.float64)
                a1 = np.array([r["is_asr_1"] for r in ev["per_image"]], dtype=np.int64)
                a10 = np.array([r["is_asr_10"] for r in ev["per_image"]], dtype=np.int64)
                seed_ph[seed] = ph
                s_asr1.append(100.0 * float(np.mean(a1)))
                s_asr10.append(100.0 * float(np.mean(a10)))
                s_map.append(float(ev["map_50"]))
                s_mt.append(float(np.mean([r["text_contamination_drift"] for r in ev["per_image"]])))
                s_mv.append(float(np.mean([r["visual_memory_drift"] for r in ev["per_image"]])))
                s_low_iou.append(float(np.mean([r["frac_low_iou_lt_025"] for r in ev["per_image"]])))
                s_high_iomin.append(float(np.mean([r["frac_high_iomin_ge_065"] for r in ev["per_image"]])))
                last_a1 = a1
                if seed == run_seeds[0]:
                    for item in ev["per_image"]:
                        per_img_log.append({"regime": regime, "attack": atk, "seed": seed, **item})

            key = f"{regime}__{atk}"
            tt = two_tier_multiseed_inference(
                seed_ph, clean_ph, n_boot=cfg.evaluation.bootstrap_replicates, seed=cfg.evaluation.bootstrap_seed
            )
            two_tier_map[key] = tt
            pval = float(tt["tier2c_cluster_pooled_vs_baseline"]["p_value"])
            raw_p[key] = pval
            ci = bootstrap_ci_95(
                np.mean(np.stack(list(seed_ph.values()), axis=1), axis=1),
                n_boot=cfg.evaluation.bootstrap_replicates,
                seed=cfg.evaluation.bootstrap_seed,
            )
            wlo, whi = wilson_score_interval(int(np.sum(last_a1)), int(last_a1.size))
            mcn = exact_mcnemar_test(clean_a1, last_a1)
            rows.append({
                "model_tag": adapter.model_tag,
                "regime": regime,
                "attack": atk,
                "phantom_mean": float(tt["tier1_seed_stability"]["mean"]),
                "phantom_sd": float(tt["tier1_seed_stability"]["sd"]),
                "phantom_ci_95": list(ci),
                "asr_1_pct": float(np.mean(s_asr1)),
                "asr_1_wilson_95": [100.0 * wlo, 100.0 * whi],
                "asr_10_pct": float(np.mean(s_asr10)),
                "map_50": float(np.mean(s_map)),
                "visual_memory_drift": float(np.mean(s_mv)),
                "text_contamination_drift": float(np.mean(s_mt)),
                "frac_low_iou_lt_025": float(np.mean(s_low_iou)),
                "frac_high_iomin_ge_065": float(np.mean(s_high_iomin)),
                "p_wilcoxon": pval,
                "mcnemar_p": float(mcn["p_value"]),
                "icc_2_1": float(tt["tier2b_inter_seed_consistency"]["icc_2_1"]),
            })

    holm = holm_bonferroni_adjust(raw_p)
    for row in rows:
        row["p_holm"] = holm[f"{row['regime']}__{row['attack']}"]

    save_jsonl(per_img_log, cfg.paths.logs_dir / "task1_per_image_telemetry.jsonl")
    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task1_fabrication_benchmark",
        "model_tag": adapter.model_tag,
        "benchmark_rows": rows,
        "two_tier_details": two_tier_map,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task1_fabrication_benchmark.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 1: Open-Vocabulary Phantom Flooding Benchmark")
    run_task(config_from_args(parser.parse_args()))
