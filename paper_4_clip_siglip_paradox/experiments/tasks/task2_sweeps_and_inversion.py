# -*- coding: utf-8 -*-
"""
Task 2 (Paper 4): Unsaturated 6-Budget Sweep, Multi-Concept Dose-Response (K),
Cross-Objective Telemetry Ranking Inversion & Image-Grouped Incremental R^2_cv + VIF.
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

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import AttackRunSpec
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json
from paper_4_clip_siglip_paradox.utils.stats import (
    cross_objective_ranking_inversion,
    image_grouped_incremental_r2,
)


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Quét ngân sách eps, dose-response K, kiểm tra cross-objective inversion và incremental R^2_cv."""
    sweep_attacks = [
        "gaussian_noise",
        "untargeted_infonce",
        "single_hijack_ce",
        "single_hijack_bce",
        "adversarial_hubness",
        "patch_memory_disrupt",
        "attention_scatter",
        "mcf",
        "mcf_preserve",
    ]
    eps_grid = cfg.attack.budget_sweep_eps_255[:3] if cfg.tiny_offline else cfg.attack.budget_sweep_eps_255
    k_grid = cfg.attack.dose_response_k_concepts[:3] if cfg.tiny_offline else cfg.attack.dose_response_k_concepts
    seed = cfg.attack.seeds[0]

    budget_sweep: Dict[str, List[Dict[str, Any]]] = {}
    dose_response_k: Dict[str, List[Dict[str, Any]]] = {}
    inversions: List[Dict[str, Any]] = []

    for model_alias in cfg.models.primary_models:
        adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, model_alias)
        clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
        clean_ev = evaluate_images_on_adapter(
            adapter, bundle.eval_samples, clean_batch, text_embeds,
            norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
        )
        clean_probs_list = [clean_ev["probs"][i] for i in range(len(bundle.eval_samples))]

        # 1) Quét ngân sách eps + Cross-Objective Inversion & Image-Grouped Regression
        m_eps_rows: List[Dict[str, Any]] = []
        for eps_255 in eps_grid:
            eps = float(eps_255) / 255.0
            alpha = max(eps / 8.0, 0.25 / 255.0)
            atk_summaries: List[Dict[str, Any]] = []
            reg_img_ids: List[int] = []
            reg_y_drop: List[float] = []
            reg_mem_drift: List[float] = []
            reg_route_metric: List[float] = []

            for atk in sweep_attacks:
                spec = AttackRunSpec(
                    attack_name=atk,
                    epsilon=eps,
                    alpha=alpha,
                    steps=cfg.attack.pgd_steps,
                    seed=seed,
                    k_concepts=cfg.attack.default_k_flood,
                    fg_preserve_weight=cfg.attack.fg_preserve_weight,
                )
                adv_batch, _ = get_or_generate_adv_batch(
                    cfg, adapter, bundle.eval_samples, text_embeds, spec, extra_tag="sweep"
                )
                ev = evaluate_images_on_adapter(
                    adapter, bundle.eval_samples, adv_batch, text_embeds,
                    norm_mode="native",
                    activation_threshold=cfg.defense.activation_threshold,
                    clean_cache_comps=clean_ev["comps"],
                    clean_probs_list=clean_probs_list,
                )
                mean_ph = float(np.mean([r["phantom_count"] for r in ev["per_image"]]))
                mean_top1_drop = 100.0 * float(
                    np.mean([c["top1_any_present"] - a["top1_any_present"] for c, a in zip(clean_ev["per_image"], ev["per_image"])])
                )
                mean_turnover = 100.0 * float(np.mean([r["topk_turnover"] for r in ev["per_image"]]))
                mean_mem_drift = float(np.mean([r["patch_memory_drift"] for r in ev["per_image"]]))
                atk_summaries.append({
                    "attack": atk,
                    "phantom_mean": mean_ph,
                    "top1_drop_pp": mean_top1_drop,
                    "topk_turnover_pct": mean_turnover,
                    "patch_memory_drift": mean_mem_drift,
                })
                for c_row, a_row in zip(clean_ev["per_image"], ev["per_image"]):
                    reg_img_ids.append(int(a_row["image_id"]))
                    reg_y_drop.append(float(c_row["f1"] - a_row["f1"]))
                    reg_mem_drift.append(float(a_row["patch_memory_drift"]))
                    reg_route_metric.append(float(a_row["topk_turnover"]))

            mcf_entry = next(x for x in atk_summaries if x["attack"] == "mcf")
            m_eps_rows.append({"eps_255": float(eps_255), **mcf_entry})

            inv = cross_objective_ranking_inversion(
                atk_summaries,
                telemetry_key="topk_turnover_pct",
                severity_key="top1_drop_pp",
                margin_threshold=cfg.evaluation.inversion_margin_pp,
                higher_telemetry_means_worse=True,
            )
            reg = image_grouped_incremental_r2(
                image_ids=reg_img_ids,
                y_target=reg_y_drop,
                x_memory_drift=reg_mem_drift,
                x_routing_metric=reg_route_metric,
                n_splits=cfg.evaluation.cv_folds,
                seed=cfg.evaluation.bootstrap_seed,
            )
            inversions.append({
                "model_tag": adapter.model_tag,
                "eps_255": float(eps_255),
                **inv,
                **reg,
                "per_attack_summary": atk_summaries,
            })

        budget_sweep[adapter.model_tag] = m_eps_rows

        # 2) Dose-Response theo số lượng khái niệm mục tiêu K
        k_rows: List[Dict[str, Any]] = []
        for k_val in k_grid:
            spec_k = AttackRunSpec(
                attack_name="mcf",
                epsilon=cfg.attack.epsilon,
                alpha=cfg.attack.alpha,
                steps=cfg.attack.pgd_steps,
                seed=seed,
                k_concepts=int(k_val),
            )
            adv_k, _ = get_or_generate_adv_batch(
                cfg, adapter, bundle.eval_samples, text_embeds, spec_k, extra_tag="dose_k"
            )
            ev_k = evaluate_images_on_adapter(
                adapter, bundle.eval_samples, adv_k, text_embeds,
                norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
            )
            k_rows.append({
                "k_concepts": int(k_val),
                "phantom_mean": float(np.mean([r["phantom_count"] for r in ev_k["per_image"]])),
                "asr_1_pct": 100.0 * float(np.mean([r["asr_1"] for r in ev_k["per_image"]])),
                "f1": float(np.mean([r["f1"] for r in ev_k["per_image"]])),
            })
        dose_response_k[adapter.model_tag] = k_rows

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task2_sweeps_and_inversion",
        "budget_sweep": budget_sweep,
        "dose_response_k": dose_response_k,
        "cross_objective_inversions": inversions,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task2_sweeps_and_inversion.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 2: Budget/Dose Sweeps & Cross-Objective Inversion")
    run_task(config_from_args(parser.parse_args()))
