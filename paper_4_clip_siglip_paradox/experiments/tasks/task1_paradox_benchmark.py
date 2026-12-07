# -*- coding: utf-8 -*-
"""
Task 1 (Paper 4): Benchmark chính Softmax-Free Paradox & 2x2 Normalization Swap (Training x Inference)
kèm kiểm định thống kê Two-Tier Multi-Seed, Wilcoxon + r_rb, Wilson CI, Exact McNemar,
Holm-Bonferroni, 2x2 RM-ANOVA và ECE/Brier calibration.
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
from paper_4_clip_siglip_paradox.core.adapters import calibrate_sigmoid_bias_for_target_fpr
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json, save_jsonl
from paper_4_clip_siglip_paradox.utils.stats import (
    bootstrap_ci_95,
    compute_ece_and_brier,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    repeated_measures_anova_2x2,
    two_tier_multiseed_inference,
    wilson_score_interval,
)


def _flatten_multilabel_ece(probs_mat: np.ndarray, samples: List[Any]) -> Dict[str, float]:
    y_true = np.zeros_like(probs_mat, dtype=np.int64)
    for i, s in enumerate(samples):
        for c in s.present_class_ids:
            if 0 <= c < y_true.shape[1]:
                y_true[i, c] = 1
    return compute_ece_and_brier(probs_mat.ravel(), y_true.ravel())


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Chạy Benchmark chính đa hạt giống & phân tách 2x2 Training Objective x Inference Normalization."""
    attacks = ["clean", "gaussian_noise", "untargeted_infonce", "single_hijack_bce", "mcf", "mcf_preserve"]
    main_rows: List[Dict[str, Any]] = []
    two_tier_details: Dict[str, Any] = {}
    swap_cells_raw: Dict[str, np.ndarray] = {}
    swap_cells_summary: Dict[str, Dict[str, Any]] = {}
    raw_pvals: Dict[str, float] = {}
    per_image_log: List[Dict[str, Any]] = []

    for model_alias in cfg.models.primary_models:
        adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, model_alias)
        clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
        clean_eval = evaluate_images_on_adapter(
            adapter,
            bundle.eval_samples,
            clean_batch,
            text_embeds,
            norm_mode="native",
            activation_threshold=cfg.defense.activation_threshold,
        )
        clean_phantoms = np.array([r["phantom_count"] for r in clean_eval["per_image"]], dtype=np.float64)
        clean_probs_list = [clean_eval["probs"][i] for i in range(len(bundle.eval_samples))]

        for atk in attacks:
            seed_phantoms: Dict[int, np.ndarray] = {}
            seed_asr1: List[float] = []
            seed_asr5: List[float] = []
            seed_top1: List[float] = []
            seed_f1: List[float] = []
            seed_ece: List[float] = []
            last_asr1_bin = np.zeros(len(bundle.eval_samples), dtype=np.int64)

            run_seeds = [cfg.attack.seeds[0]] if atk == "clean" else list(cfg.attack.seeds)
            for seed in run_seeds:
                if atk == "clean":
                    ev = clean_eval
                else:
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
                    adv_batch, _ = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec)
                    ev = evaluate_images_on_adapter(
                        adapter,
                        bundle.eval_samples,
                        adv_batch,
                        text_embeds,
                        norm_mode="native",
                        activation_threshold=cfg.defense.activation_threshold,
                        clean_cache_comps=clean_eval["comps"],
                        clean_probs_list=clean_probs_list,
                    )

                ph = np.array([r["phantom_count"] for r in ev["per_image"]], dtype=np.float64)
                a1 = np.array([r["asr_1"] for r in ev["per_image"]], dtype=np.int64)
                a5 = np.array([r["asr_5"] for r in ev["per_image"]], dtype=np.int64)
                t1 = np.array([r["top1_any_present"] for r in ev["per_image"]], dtype=np.float64)
                f1s = np.array([r["f1"] for r in ev["per_image"]], dtype=np.float64)
                cal_m = _flatten_multilabel_ece(ev["probs"], bundle.eval_samples)

                seed_phantoms[seed] = ph
                seed_asr1.append(100.0 * float(np.mean(a1)))
                seed_asr5.append(100.0 * float(np.mean(a5)))
                seed_top1.append(100.0 * float(np.mean(t1)))
                seed_f1.append(float(np.mean(f1s)))
                seed_ece.append(cal_m["ece"])
                last_asr1_bin = a1

                if seed == run_seeds[0]:
                    for row in ev["per_image"]:
                        per_image_log.append({"model_tag": adapter.model_tag, "attack": atk, "seed": seed, **row})

            key_id = f"{adapter.model_tag}__{atk}"
            tt = two_tier_multiseed_inference(
                seed_phantoms,
                clean_phantoms,
                n_boot=cfg.evaluation.bootstrap_replicates,
                seed=cfg.evaluation.bootstrap_seed,
            )
            two_tier_details[key_id] = tt
            p_val = float(tt["tier2c_cluster_pooled_vs_baseline"]["p_value"])
            raw_pvals[key_id] = p_val

            ci_ph = bootstrap_ci_95(
                np.mean(np.stack(list(seed_phantoms.values()), axis=1), axis=1),
                n_boot=cfg.evaluation.bootstrap_replicates,
                seed=cfg.evaluation.bootstrap_seed,
            )
            w_lo, w_hi = wilson_score_interval(int(np.sum(last_asr1_bin)), int(last_asr1_bin.size))
            clean_a1_bin = np.array([r["asr_1"] for r in clean_eval["per_image"]], dtype=np.int64)
            mcn = exact_mcnemar_test(clean_a1_bin, last_asr1_bin)

            main_rows.append({
                "model_tag": adapter.model_tag,
                "family": adapter.family,
                "attack": atk,
                "norm_mode": adapter.native_norm_mode,
                "phantom_mean": float(tt["tier1_seed_stability"]["mean"]),
                "phantom_sd": float(tt["tier1_seed_stability"]["sd"]),
                "phantom_ci_95": list(ci_ph),
                "asr_1_pct": float(np.mean(seed_asr1)),
                "asr_1_wilson_95": [100.0 * w_lo, 100.0 * w_hi],
                "asr_5_pct": float(np.mean(seed_asr5)),
                "top1_pct": float(np.mean(seed_top1)),
                "f1": float(np.mean(seed_f1)),
                "ece": float(np.mean(seed_ece)),
                "p_wilcoxon": p_val,
                "mcnemar_p": float(mcn["p_value"]),
                "icc_2_1": float(tt["tier2b_inter_seed_consistency"]["icc_2_1"]),
            })

        # Hiệu chuẩn FPR-matched bias_shift trên calibration pool độc lập (N_cal)
        # để so sánh công bằng tuyệt đối CLIP vs. SigLIP ở chế độ infer_sigmoid (không bị algebraic tautology)
        cal_batch = torch.stack([s.image_tensor for s in bundle.cal_samples], dim=0)
        cal_eval = evaluate_images_on_adapter(
            adapter,
            bundle.cal_samples,
            cal_batch,
            text_embeds,
            norm_mode="native",
            activation_threshold=cfg.defense.activation_threshold,
        )
        sig_cal = calibrate_sigmoid_bias_for_target_fpr(
            cal_logits=cal_eval["logits"],
            cal_absent_sets=[s.absent_class_ids for s in bundle.cal_samples],
            target_fpr=cfg.defense.target_fpr,
            activation_threshold=cfg.defense.activation_threshold,
        )

        # Đánh giá 2x2 Normalization Swap trên tấn công MCF (seed đầu tiên) với Sigmoid đã hiệu chuẩn FPR-matched
        spec_mcf = AttackRunSpec(
            attack_name="mcf",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=cfg.attack.seeds[0],
            restarts=cfg.attack.pgd_restarts,
            random_start=cfg.attack.random_start,
            k_concepts=cfg.attack.default_k_flood,
        )
        mcf_batch, _ = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec_mcf)
        for infer_mode in ("softmax", "sigmoid"):
            b_shift = sig_cal["bias_shift"] if infer_mode == "sigmoid" else 0.0
            ev_clean_sw = evaluate_images_on_adapter(
                adapter,
                bundle.eval_samples,
                clean_batch,
                text_embeds,
                norm_mode=infer_mode,
                activation_threshold=cfg.defense.activation_threshold,
                bias_shift=b_shift,
            )
            ev_sw = evaluate_images_on_adapter(
                adapter,
                bundle.eval_samples,
                mcf_batch,
                text_embeds,
                norm_mode=infer_mode,
                activation_threshold=cfg.defense.activation_threshold,
                bias_shift=b_shift,
            )
            cell_name = f"{adapter.family}_train__infer_{infer_mode}"
            ph_sw = np.array([r["phantom_count"] for r in ev_sw["per_image"]], dtype=np.float64)
            swap_cells_raw[cell_name] = ph_sw
            swap_cells_summary[cell_name] = {
                "model_tag": adapter.model_tag,
                "calibrated_bias_shift": float(b_shift),
                "clean_cal_absent_fpr": float(sig_cal["clean_cal_absent_fpr"]) if infer_mode == "sigmoid" else 0.0,
                "clean_eval_phantom_mean": float(np.mean([r["phantom_count"] for r in ev_clean_sw["per_image"]])),
                "phantom_mean": float(np.mean(ph_sw)),
                "asr_1_pct": 100.0 * float(np.mean([r["asr_1"] for r in ev_sw["per_image"]])),
                "f1": float(np.mean([r["f1"] for r in ev_sw["per_image"]])),
            }

    holm = holm_bonferroni_adjust(raw_pvals)
    for row in main_rows:
        row["p_holm"] = holm[f"{row['model_tag']}__{row['attack']}"]

    # Tính 2x2 RM-ANOVA nếu đủ cặp Softmax-trained (CLIP) vs. Sigmoid-trained (SigLIP)
    anova_swap = None
    if all(
        k in swap_cells_raw
        for k in (
            "clip_train__infer_softmax",
            "siglip_train__infer_softmax",
            "clip_train__infer_sigmoid",
            "siglip_train__infer_sigmoid",
        )
    ):
        anova_swap = repeated_measures_anova_2x2(
            y00=swap_cells_raw["clip_train__infer_softmax"],
            y10=swap_cells_raw["siglip_train__infer_softmax"],
            y01=swap_cells_raw["clip_train__infer_sigmoid"],
            y11=swap_cells_raw["siglip_train__infer_sigmoid"],
            factor_a_name="TrainingObjective",
            factor_b_name="InferenceNorm",
            n_boot=cfg.evaluation.bootstrap_replicates,
            seed=cfg.evaluation.bootstrap_seed,
        )

    save_jsonl(per_image_log, cfg.paths.logs_dir / "task1_per_image_telemetry.jsonl")
    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task1_paradox_benchmark",
        "main_paradox_rows": main_rows,
        "norm_swap_2x2": {
            "cells": swap_cells_summary,
            "anova_2x2": anova_swap,
        },
        "two_tier_details": two_tier_details,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task1_paradox_benchmark.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 1: Main Softmax-Free Paradox Benchmark")
    run_task(config_from_args(parser.parse_args()))
