# -*- coding: utf-8 -*-
"""
Task 5 (Paper 4): Benchmark 9 chế độ phòng thủ (HHG + Ablations + 8 Baselines) + Pareto Frontier
+ Adaptive-MCF Evasion Limits + Disjoint Calibration ROC/TPR@5%FPR + Exact McNemar & Holm-Bonferroni.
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
from paper_4_clip_siglip_paradox.core.telemetry import compute_concept_flood_metrics
from paper_4_clip_siglip_paradox.defenses.hubness_guardrail import (
    HypersphericalHubnessGuardrail,
    apply_posthoc_softmax,
    apply_temperature_scaling_sigmoid,
    apply_threshold_elevation,
    apply_topk_cap,
    predict_multicrop_tta,
    preprocess_bit_depth_defense,
    preprocess_gaussian_blur_defense,
    preprocess_jpeg_defense,
    score_clean_bank_ood,
)
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json
from paper_4_clip_siglip_paradox.utils.stats import (
    compute_detector_roc_metrics,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_diff_test,
)


def _eval_probs_matrix(
    probs_mat: np.ndarray,
    logits_mat: np.ndarray,
    samples: List[Any],
    threshold: float,
) -> Dict[str, Any]:
    phs, f1s, a1s, a5s = [], [], [], []
    for i, s in enumerate(samples):
        m = compute_concept_flood_metrics(
            probs=probs_mat[i],
            logits=logits_mat[i],
            present_ids=s.present_class_ids,
            absent_ids=s.absent_class_ids,
            primary_id=s.primary_class_id,
            threshold=threshold,
        )
        phs.append(float(m["phantom_count"]))
        f1s.append(float(m["f1"]))
        a1s.append(int(m["asr_1"]))
        a5s.append(int(m["asr_5"]))
    return {
        "phantoms": np.asarray(phs, dtype=np.float64),
        "f1": np.asarray(f1s, dtype=np.float64),
        "asr1": np.asarray(a1s, dtype=np.int64),
        "asr5": np.asarray(a5s, dtype=np.int64),
    }


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Đánh giá đầy đủ 9 phòng thủ trên model SigLIP chính (hoặc model đầu tiên nếu không có SigLIP)."""
    target_alias = next(
        (m for m in cfg.models.primary_models if "siglip" in m.lower()),
        cfg.models.primary_models[0],
    )
    adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, target_alias)
    t_np = text_embeds.detach().cpu().numpy()
    text_sim = np.matmul(t_np, t_np.T)

    # 1) Hiệu chỉnh HHG hoàn toàn trên calibration pool độc lập (N_cal)
    cal_batch = torch.stack([s.image_tensor for s in bundle.cal_samples], dim=0)
    cal_ev = evaluate_images_on_adapter(
        adapter, bundle.cal_samples, cal_batch, text_embeds,
        norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
    )
    hhg = HypersphericalHubnessGuardrail(
        target_fpr=cfg.defense.target_fpr,
        activation_threshold=cfg.defense.activation_threshold,
    )
    cal_state = hhg.fit_calibration(cal_ev["logits"], cal_ev["probs"], cal_ev["embeds"], t_np)

    # 2) Đánh giá trên eval cohort (Clean, MCF, Adaptive-MCF)
    clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    clean_ev = evaluate_images_on_adapter(
        adapter, bundle.eval_samples, clean_batch, text_embeds,
        norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
    )
    seed = cfg.attack.seeds[0]
    spec_mcf = AttackRunSpec(
        attack_name="mcf",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=seed,
        k_concepts=cfg.attack.default_k_flood,
    )
    spec_adapt = AttackRunSpec(
        attack_name="adaptive_mcf",
        epsilon=cfg.attack.epsilon,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.pgd_steps,
        seed=seed,
        k_concepts=cfg.attack.default_k_flood,
        adaptive_hhg_weight=cfg.attack.adaptive_hhg_weight,
        adaptive_ortho_weight=cfg.attack.adaptive_ortho_weight,
    )
    mcf_batch, _ = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec_mcf)
    adapt_batch, _ = get_or_generate_adv_batch(
        cfg,
        adapter,
        bundle.eval_samples,
        text_embeds,
        spec_adapt,
        hhg_ref_stats={"clean_logit_mean": cal_state.clean_logit_mean},
    )

    mcf_ev = evaluate_images_on_adapter(
        adapter, bundle.eval_samples, mcf_batch, text_embeds,
        norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
    )
    adapt_ev = evaluate_images_on_adapter(
        adapter, bundle.eval_samples, adapt_batch, text_embeds,
        norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
    )

    # 3) Đánh giá bộ phát hiện ROC / TPR@5%FPR cho HHG + 3 ablations + CleanBankOOD
    roc_benchmarks: Dict[str, Any] = {}
    for det_name, mode_fn in [
        ("hhg_full", lambda l, p, e: hhg.score_anomaly(l, p, text_sim, mode="full")["score"]),
        ("hhg_hubness_only", lambda l, p, e: hhg.score_anomaly(l, p, text_sim, mode="hubness_only")["score"]),
        ("hhg_margin_only", lambda l, p, e: hhg.score_anomaly(l, p, text_sim, mode="margin_only")["score"]),
        ("hhg_dispersion_only", lambda l, p, e: hhg.score_anomaly(l, p, text_sim, mode="dispersion_only")["score"]),
        ("clean_bank_ood", lambda l, p, e: score_clean_bank_ood(e, cal_state)),
    ]:
        c_scores = [mode_fn(clean_ev["logits"][i], clean_ev["probs"][i], clean_ev["embeds"][i]) for i in range(len(bundle.eval_samples))]
        m_scores = [mode_fn(mcf_ev["logits"][i], mcf_ev["probs"][i], mcf_ev["embeds"][i]) for i in range(len(bundle.eval_samples))]
        a_scores = [mode_fn(adapt_ev["logits"][i], adapt_ev["probs"][i], adapt_ev["embeds"][i]) for i in range(len(bundle.eval_samples))]
        roc_benchmarks[det_name] = {
            "vs_mcf": compute_detector_roc_metrics(c_scores, m_scores, target_fpr=cfg.defense.target_fpr, n_boot=min(500, cfg.evaluation.bootstrap_replicates)),
            "vs_adaptive_mcf": compute_detector_roc_metrics(c_scores, a_scores, target_fpr=cfg.defense.target_fpr, n_boot=min(500, cfg.evaluation.bootstrap_replicates)),
        }

    # 4) Benchmark 9 phòng thủ giảm thiểu (Mitigation Suite) trên cả MCF và Adaptive-MCF
    def _run_defense_on_eval(def_name: str, images_b: torch.Tensor, ev_d: Dict[str, Any]) -> Dict[str, Any]:
        n = len(bundle.eval_samples)
        if def_name == "none_raw":
            return _eval_probs_matrix(ev_d["probs"], ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "hhg_mitigate":
            out_p = np.stack([hhg.mitigate_probs(ev_d["logits"][i], ev_d["probs"][i], text_sim, topk_cap=cfg.defense.topk_cap_k)[0] for i in range(n)], axis=0)
            return _eval_probs_matrix(out_p, ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "posthoc_softmax":
            out_p = np.stack([apply_posthoc_softmax(ev_d["logits"][i]) for i in range(n)], axis=0)
            return _eval_probs_matrix(out_p, ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "temperature_scaling":
            out_p = np.stack([apply_temperature_scaling_sigmoid(ev_d["logits"][i], temperature=2.0) for i in range(n)], axis=0)
            return _eval_probs_matrix(out_p, ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "threshold_elevation":
            elev = max(cfg.defense.threshold_grid)
            out_p = np.stack([apply_threshold_elevation(ev_d["probs"][i], elevated_threshold=elev) for i in range(n)], axis=0)
            return _eval_probs_matrix(out_p, ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "topk_cap":
            out_p = np.stack([apply_topk_cap(ev_d["probs"][i], k=cfg.defense.topk_cap_k) for i in range(n)], axis=0)
            return _eval_probs_matrix(out_p, ev_d["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "jpeg_preproc":
            proc = torch.stack([preprocess_jpeg_defense(images_b[i], quality=cfg.defense.jpeg_quality) for i in range(n)], dim=0)
            ev_p = evaluate_images_on_adapter(adapter, bundle.eval_samples, proc, text_embeds, norm_mode="native", activation_threshold=cfg.defense.activation_threshold)
            return _eval_probs_matrix(ev_p["probs"], ev_p["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "gaussian_blur_preproc":
            proc = torch.stack([preprocess_gaussian_blur_defense(images_b[i], sigma=cfg.defense.gaussian_blur_sigma) for i in range(n)], dim=0)
            ev_p = evaluate_images_on_adapter(adapter, bundle.eval_samples, proc, text_embeds, norm_mode="native", activation_threshold=cfg.defense.activation_threshold)
            return _eval_probs_matrix(ev_p["probs"], ev_p["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "bit_depth_preproc":
            proc = torch.stack([preprocess_bit_depth_defense(images_b[i], bits=cfg.defense.bit_depth) for i in range(n)], dim=0)
            ev_p = evaluate_images_on_adapter(adapter, bundle.eval_samples, proc, text_embeds, norm_mode="native", activation_threshold=cfg.defense.activation_threshold)
            return _eval_probs_matrix(ev_p["probs"], ev_p["logits"], bundle.eval_samples, cfg.defense.activation_threshold)
        if def_name == "multicrop_tta":
            l_arr, p_arr = [], []
            for i in range(n):
                li, pi = predict_multicrop_tta(adapter, images_b[i], text_embeds, num_crops=cfg.defense.tta_num_crops, norm_mode="native")
                l_arr.append(li)
                p_arr.append(pi)
            return _eval_probs_matrix(np.stack(p_arr, axis=0), np.stack(l_arr, axis=0), bundle.eval_samples, cfg.defense.activation_threshold)
        raise ValueError(f"Không nhận diện defense '{def_name}'.")

    defense_names = [
        "none_raw",
        "hhg_mitigate",
        "posthoc_softmax",
        "temperature_scaling",
        "threshold_elevation",
        "topk_cap",
        "jpeg_preproc",
        "gaussian_blur_preproc",
        "bit_depth_preproc",
        "multicrop_tta",
    ]
    defense_rows: List[Dict[str, Any]] = []
    raw_p: Dict[str, float] = {}

    for atk_name, atk_batch, atk_ev in (("mcf", mcf_batch, mcf_ev), ("adaptive_mcf", adapt_batch, adapt_ev)):
        raw_res = _run_defense_on_eval("none_raw", atk_batch, atk_ev)
        raw_ph_mean = float(np.mean(raw_res["phantoms"]))
        for d_name in defense_names:
            c_res = _run_defense_on_eval(d_name, clean_batch, clean_ev)
            a_res = _run_defense_on_eval(d_name, atk_batch, atk_ev)
            post_ph = float(np.mean(a_res["phantoms"]))
            red_pct = (100.0 * (raw_ph_mean - post_ph) / raw_ph_mean) if raw_ph_mean > 1e-9 else 0.0
            diff_test = paired_diff_test(raw_res["phantoms"], a_res["phantoms"], n_boot=min(2000, cfg.evaluation.bootstrap_replicates))
            mcn_asr1 = exact_mcnemar_test(raw_res["asr1"], a_res["asr1"])
            key = f"{d_name}__{atk_name}"
            raw_p[key] = float(diff_test["p_value"])
            defense_rows.append({
                "model_tag": adapter.model_tag,
                "defense_name": d_name,
                "attack_name": atk_name,
                "clean_f1": float(np.mean(c_res["f1"])),
                "adv_phantom_mean": post_ph,
                "phantom_reduction_pct": float(red_pct),
                "post_asr_1_pct": 100.0 * float(np.mean(a_res["asr1"])),
                "post_asr_5_pct": 100.0 * float(np.mean(a_res["asr5"])),
                "wilcoxon_p": float(diff_test["p_value"]),
                "rank_biserial_r": float(diff_test["rank_biserial_r"]),
                "mcnemar_asr1_p": float(mcn_asr1["p_value"]),
            })

    holm = holm_bonferroni_adjust(raw_p)
    for row in defense_rows:
        row["p_holm"] = holm[f"{row['defense_name']}__{row['attack_name']}"]

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task5_defense_evaluation",
        "model_tag": adapter.model_tag,
        "calibration_threshold_hhg": float(cal_state.anomaly_threshold),
        "roc_benchmarks": roc_benchmarks,
        "defense_rows": defense_rows,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task5_defense_evaluation.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 5: 9-Defense Benchmark & Adaptive Limits")
    run_task(config_from_args(parser.parse_args()))
