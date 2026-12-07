# -*- coding: utf-8 -*-
"""
Task 3 (Paper 4): Phẫu thuật nhân quả 2x2 tại nút cổ chai Pooling (V_patch x A_pool)
kèm Exact Reconstruction Check, 2x2 RM-ANOVA (eta_p^2), Spatial Hit Rate và Holm-Bonferroni.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import AttackRunSpec
from paper_4_clip_siglip_paradox.core.causal_pooling_surgery import POOLING_ARMS, run_2x2_pooling_interventions
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.core.telemetry import (
    compute_concept_flood_metrics,
    compute_spatial_attention_hit_rate,
)
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json
from paper_4_clip_siglip_paradox.utils.stats import repeated_measures_anova_2x2


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Thực thi phẫu thuật nhân quả 2x2 V_patch x A_pool cho mọi model có attention pooling."""
    results_by_model: Dict[str, Any] = {}
    seed = cfg.attack.seeds[0]

    for model_alias in cfg.models.primary_models:
        adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, model_alias)
        if not adapter.supports_pooling_surgery:
            continue

        spec = AttackRunSpec(
            attack_name="mcf",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=seed,
            k_concepts=cfg.attack.default_k_flood,
        )
        adv_batch, _ = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec)

        per_arm_phantoms: Dict[str, List[float]] = {a: [] for a in POOLING_ARMS}
        per_arm_f1: Dict[str, List[float]] = {a: [] for a in POOLING_ARMS}
        per_arm_hit: Dict[str, List[float]] = {a: [] for a in POOLING_ARMS}
        max_recon_err = 0.0

        for idx, sample in enumerate(bundle.eval_samples):
            res = run_2x2_pooling_interventions(
                adapter=adapter,
                clean_image=sample.image_tensor.unsqueeze(0),
                adv_image=adv_batch[idx : idx + 1],
                text_embeds=text_embeds,
                norm_mode="native",
            )
            max_recon_err = max(
                max_recon_err,
                res["reconstruction_max_abs_err_clean"],
                res["reconstruction_max_abs_err_attack"],
            )
            for arm_name in POOLING_ARMS:
                arm_d = res["arms"][arm_name]
                m = compute_concept_flood_metrics(
                    probs=arm_d["probs"][0].cpu().numpy(),
                    logits=arm_d["logits"][0].cpu().numpy(),
                    present_ids=sample.present_class_ids,
                    absent_ids=sample.absent_class_ids,
                    primary_id=sample.primary_class_id,
                    threshold=cfg.defense.activation_threshold,
                )
                hit = compute_spatial_attention_hit_rate(
                    arm_d["attn_weights"], res["comp_clean"].grid_hw, sample.gt_boxes_xyxy
                )
                per_arm_phantoms[arm_name].append(float(m["phantom_count"]))
                per_arm_f1[arm_name].append(float(m["f1"]))
                per_arm_hit[arm_name].append(float(hit) if np.isfinite(hit) else 0.0)

        anova_ph = repeated_measures_anova_2x2(
            y00=per_arm_phantoms["clean"],
            y10=per_arm_phantoms["memory_only"],
            y01=per_arm_phantoms["routing_only"],
            y11=per_arm_phantoms["attack"],
            factor_a_name="V_patch",
            factor_b_name="A_pool",
            n_boot=cfg.evaluation.bootstrap_replicates,
            seed=cfg.evaluation.bootstrap_seed,
        )
        anova_f1 = repeated_measures_anova_2x2(
            y00=per_arm_f1["clean"],
            y10=per_arm_f1["memory_only"],
            y01=per_arm_f1["routing_only"],
            y11=per_arm_f1["attack"],
            factor_a_name="V_patch",
            factor_b_name="A_pool",
            n_boot=cfg.evaluation.bootstrap_replicates,
            seed=cfg.evaluation.bootstrap_seed,
        )

        arm_summary = {
            arm: {
                "phantom_mean": float(np.mean(per_arm_phantoms[arm])),
                "f1_mean": float(np.mean(per_arm_f1[arm])),
                "spatial_hit_rate_mean": float(np.mean(per_arm_hit[arm])),
            }
            for arm in POOLING_ARMS
        }
        results_by_model[adapter.model_tag] = {
            "family": adapter.family,
            "max_reconstruction_err": float(max_recon_err),
            "arm_summary": arm_summary,
            "anova_2x2_phantoms": anova_ph,
            "anova_2x2_f1": anova_f1,
        }

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task3_causal_pooling_surgery",
        "models": results_by_model,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task3_causal_pooling_surgery.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 3: 2x2 Causal Pooling Surgery")
    run_task(config_from_args(parser.parse_args()))
