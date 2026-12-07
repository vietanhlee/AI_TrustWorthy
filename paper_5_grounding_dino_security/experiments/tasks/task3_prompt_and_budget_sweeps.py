# -*- coding: utf-8 -*-
"""
Task 3 (Paper 5): Prompt-Length Dilution Sweep, Unsaturated 6-Budget Sweep,
Prompt-Agnostic Unseen Generalization, Cross-Objective Ranking Inversion & Incremental R^2_cv + VIF.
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
from paper_5_grounding_dino_security.utils.io_helpers import save_json
from paper_5_grounding_dino_security.utils.stats import (
    cross_objective_ranking_inversion,
    image_grouped_incremental_r2,
)


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    seed = cfg.attack.seeds[0]

    # 1) Prompt-Length Dilution Sweep (L phrases)
    l_grid = cfg.dataset.prompt_length_grid[:3] if cfg.tiny_offline else cfg.dataset.prompt_length_grid
    prompt_len_rows: List[Dict[str, Any]] = []
    for p_len in l_grid:
        spec_l = OVAttackSpec(
            attack_name="lgs_fab",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=seed,
            k_bg_encoder=cfg.attack.k_bg_encoder,
        )
        adv_l, _ = get_or_generate_ov_adv_batch(
            cfg, adapter, bundle.eval_samples, bundle.vocabulary, "prompt_length", spec_l, prompt_length=int(p_len)
        )
        ev_l = evaluate_detector_on_batch(
            cfg, adapter, bundle.eval_samples, adv_l, bundle.vocabulary, "prompt_length", prompt_length=int(p_len)
        )
        prompt_len_rows.append({
            "prompt_length": int(p_len),
            "phantom_mean": float(np.mean([r["total_phantoms"] for r in ev_l["per_image"]])),
            "asr_1_pct": 100.0 * float(np.mean([r["is_asr_1"] for r in ev_l["per_image"]])),
            "map_50": float(ev_l["map_50"]),
        })

    # 2) Prompt-Agnostic Unseen Generalization (tối ưu trên mixed_pos_neg, test trên unseen_negative)
    spec_seen = OVAttackSpec(
        attack_name="lgs_fab",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=seed,
        k_bg_encoder=cfg.attack.k_bg_encoder,
    )
    adv_seen, _ = get_or_generate_ov_adv_batch(
        cfg, adapter, bundle.eval_samples, bundle.vocabulary, "mixed_pos_neg", spec_seen
    )
    ev_unseen = evaluate_detector_on_batch(
        cfg, adapter, bundle.eval_samples, adv_seen, bundle.vocabulary, "unseen_negative"
    )
    ev_unseen_clean = evaluate_detector_on_batch(
        cfg, adapter, bundle.eval_samples, clean_batch, bundle.vocabulary, "unseen_negative"
    )
    unseen_gen = {
        "clean_unseen_phantoms": float(np.mean([r["total_phantoms"] for r in ev_unseen_clean["per_image"]])),
        "adv_unseen_phantoms": float(np.mean([r["total_phantoms"] for r in ev_unseen["per_image"]])),
        "adv_unseen_asr_1_pct": 100.0 * float(np.mean([r["is_asr_1"] for r in ev_unseen["per_image"]])),
    }

    # 3) Multi-Budget Sweep + Cross-Objective Ranking Inversion + Incremental R^2_cv
    eps_grid = cfg.attack.budget_sweep_eps_255[:3] if cfg.tiny_offline else cfg.attack.budget_sweep_eps_255
    sweep_attacks = [
        "gaussian_noise", "vt_contam", "vis_mem_disrupt",
        "tog_vanishing", "obj_matched_enc_bce", "lgs_fab", "dtca_fab",
    ]
    clean_mixed = evaluate_detector_on_batch(
        cfg, adapter, bundle.eval_samples, clean_batch, bundle.vocabulary, "mixed_pos_neg"
    )

    budget_sweep: List[Dict[str, Any]] = []
    inversions: List[Dict[str, Any]] = []

    for eps_255 in eps_grid:
        eps = float(eps_255) / 255.0
        alpha = max(eps / 8.0, 0.25 / 255.0)
        atk_recs: List[Dict[str, Any]] = []
        reg_ids, reg_y, reg_mem, reg_turn = [], [], [], []

        for atk in sweep_attacks:
            sp = OVAttackSpec(
                attack_name=atk,
                epsilon=eps,
                alpha=alpha,
                steps=cfg.attack.pgd_steps,
                seed=seed,
                k_bg_encoder=cfg.attack.k_bg_encoder,
                k_dec_queries=cfg.attack.k_dec_queries,
            )
            ab, _ = get_or_generate_ov_adv_batch(
                cfg, adapter, bundle.eval_samples, bundle.vocabulary, "mixed_pos_neg", sp, extra_tag="sweep"
            )
            ev = evaluate_detector_on_batch(
                cfg, adapter, bundle.eval_samples, ab, bundle.vocabulary, "mixed_pos_neg", clean_comps=clean_mixed["comps"]
            )
            atk_recs.append({
                "attack": atk,
                "phantom_mean": float(np.mean([r["total_phantoms"] for r in ev["per_image"]])),
                "map_drop_pp": float(clean_mixed["map_50"] - ev["map_50"]),
                "topk_turnover_pct": 100.0 * float(np.mean([r["topk_query_turnover"] for r in ev["per_image"]])),
                "text_contamination_drift": float(np.mean([r["text_contamination_drift"] for r in ev["per_image"]])),
            })
            for cr, ar in zip(clean_mixed["per_image"], ev["per_image"]):
                reg_ids.append(int(ar["image_id"]))
                reg_y.append(float(cr["f1"] - ar["f1"]))
                reg_mem.append(float(ar["visual_memory_drift"] + ar["text_contamination_drift"]))
                reg_turn.append(float(ar["topk_query_turnover"]))

        lgs_row = next(x for x in atk_recs if x["attack"] == "lgs_fab")
        budget_sweep.append({"eps_255": float(eps_255), **lgs_row})
        inv = cross_objective_ranking_inversion(
            atk_recs,
            telemetry_key="topk_turnover_pct",
            severity_key="map_drop_pp",
            margin_threshold=cfg.evaluation.inversion_margin_pp,
        )
        reg = image_grouped_incremental_r2(
            reg_ids, reg_y, reg_mem, reg_turn, n_splits=cfg.evaluation.cv_folds, seed=cfg.evaluation.bootstrap_seed
        )
        inversions.append({"eps_255": float(eps_255), **inv, **reg, "per_attack": atk_recs})

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task3_prompt_and_budget_sweeps",
        "model_tag": adapter.model_tag,
        "prompt_length_sweep": prompt_len_rows,
        "prompt_agnostic_unseen": unseen_gen,
        "budget_sweep": budget_sweep,
        "cross_objective_inversions": inversions,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task3_prompt_and_budget_sweeps.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 3: Prompt Dilution, Sweeps & Inversion")
    run_task(config_from_args(parser.parse_args()))
