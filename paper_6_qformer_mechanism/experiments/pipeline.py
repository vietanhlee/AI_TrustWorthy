# -*- coding: utf-8 -*-
"""
Module: paper_6_qformer_mechanism.experiments.pipeline
Mục đích: Triển khai đầy đủ Task 0 -> Task 7 cho Paper 6:
  - Task 0: SHA-256 Adversarial Cache
  - Task 1: Q-Former Query Rank Collapse, Winning-Query Turnover & BLIP-1 Baseline Comparison
  - Task 2: 2x2 Causal Q-Former Surgery (M_ViT x A_QF + RM-ANOVA + Reconstruction Check)
  - Task 3: Multi-Budget Sweep, Cross-Task Telemetry Inversion (ITC vs. ITM) & Incremental R^2_cv + VIF
  - Task 4: Generative Cross-Task Transfer to BLIP-2 Gen & InstructBLIP (POPE Yes/No + CHAIR Captioning)
  - Task 5: Edge Latency & Paired TOST Invariance
  - Task 6: Automated Vector Figures (PDF + PNG 300 DPI)
  - Task 7: Strict-Provenance Publication Tables, LaTeX Macros, Report & SHA-256 Audit
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from paper_6_qformer_mechanism.attacks.qformer_attacks import QFAttackSpec, generate_qformer_adversarial
from paper_6_qformer_mechanism.core.adapters import QFormerModelAdapter, load_qformer_adapter
from paper_6_qformer_mechanism.core.adv_cache import AdversarialCacheManager
from paper_6_qformer_mechanism.core.causal_qformer_surgery import QFORMER_ARMS, run_2x2_qformer_causal_interventions
from paper_6_qformer_mechanism.core.config import ExperimentConfig
from paper_6_qformer_mechanism.core.dataset_loader import QFormerDatasetBundle, load_qformer_dataset
from paper_6_qformer_mechanism.core.telemetry import (
    compute_chair_hallucination,
    compute_cosine_drift_fp64,
    compute_qformer_spatial_hit_and_entropy,
    compute_query_effective_rank_and_redundancy,
)
from paper_6_qformer_mechanism.tools.reporting_and_audit import (
    generate_all_figures,
    generate_all_tables,
    generate_report_and_provenance,
)
from paper_6_qformer_mechanism.utils.device import detect_hardware_profile, resolve_device
from paper_6_qformer_mechanism.utils.io_helpers import save_json
from paper_6_qformer_mechanism.utils.stats import (
    cross_objective_ranking_inversion,
    holm_bonferroni_adjust,
    image_grouped_incremental_r2,
    paired_diff_test,
    paired_tost_equivalence,
    repeated_measures_anova_2x2,
)


def _load_primary_ret(cfg: ExperimentConfig) -> Tuple[QFormerModelAdapter, QFormerDatasetBundle, torch.Tensor, Dict[str, torch.Tensor]]:
    dev = resolve_device(cfg.device)
    alias = cfg.models.primary_retrieval_model
    adapter = load_qformer_adapter(
        cfg.models.resolve_model_id(alias),
        cfg.models.get_model_tag(alias),
        dev,
        tiny_offline=cfg.tiny_offline,
        tiny_image_size=cfg.models.tiny_offline_image_size,
        tiny_num_queries=cfg.models.tiny_offline_num_queries,
    )
    bundle = load_qformer_dataset(cfg, image_size=adapter.image_size)
    prompts = [f"a photo of a {v}" for v in bundle.vocabulary]
    t_emb, t_tok = adapter.encode_texts_for_itc(prompts)
    return adapter, bundle, t_emb, t_tok


def _get_or_gen_batch(
    cfg: ExperimentConfig,
    adapter: QFormerModelAdapter,
    bundle: QFormerDatasetBundle,
    t_emb: torch.Tensor,
    t_tok: Dict[str, torch.Tensor],
    spec: QFAttackSpec,
    extra_tag: str = "",
) -> Tuple[torch.Tensor, str]:
    mgr = AdversarialCacheManager(cfg.paths.cache_dir)
    key = mgr.build_cache_key(adapter.model_tag, spec.attack_name, spec.epsilon, spec.steps, spec.seed, f"{extra_tag}_n{len(bundle.eval_samples)}")
    ids = [s.image_id for s in bundle.eval_samples]
    if mgr.exists(key):
        c_ids, c_adv, _ = mgr.load(key, verify_sha256=True)
        if c_ids == ids:
            return c_adv, key

    v2i = {v: i for i, v in enumerate(bundle.vocabulary)}
    adv_list = []
    for s in bundle.eval_samples:
        p_idx = [v2i[o] for o in s.present_objects if o in v2i] or [0]
        n_idx = [v2i[o] for o in s.absent_objects if o in v2i] or [0]
        xa, _ = generate_qformer_adversarial(adapter, s, t_emb, t_tok, p_idx, n_idx, spec)
        adv_list.append(xa)
    batch = torch.stack(adv_list, dim=0)
    mgr.save(key, ids, batch, {"model_tag": adapter.model_tag, "attack": spec.attack_name, "eps": spec.epsilon})
    return batch, key


@torch.no_grad()
def _eval_batch_qformer(
    adapter: QFormerModelAdapter,
    bundle: QFormerDatasetBundle,
    images_b: torch.Tensor,
    t_emb: torch.Tensor,
    t_tok: Dict[str, torch.Tensor],
    clean_comps: List[Any] = None,
    clean_win_q: List[np.ndarray] = None,
) -> Dict[str, Any]:
    v2i = {v: i for i, v in enumerate(bundle.vocabulary)}
    rows, comps, wins = [], [], []
    for idx, s in enumerate(bundle.eval_samples):
        comp = adapter.extract_qformer_components(images_b[idx : idx + 1], return_grad=False)
        max_sim, win_q, _ = adapter.compute_itc_per_query_and_max(comp.query_proj_embeds, t_emb)
        itm_probs, _ = adapter.compute_itm_probabilities(comp.vit_memory, t_tok)
        p_idx = [v2i[o] for o in s.present_objects if o in v2i] or [0]
        n_idx = [v2i[o] for o in s.absent_objects if o in v2i] or [0]

        q_stats = compute_query_effective_rank_and_redundancy(comp.query_states)
        ca_stats = compute_qformer_spatial_hit_and_entropy(comp.cross_attn_weights, comp.grid_hw, s.gt_boxes_xyxy)
        w_np = win_q[0].cpu().numpy()
        win_turn = float(100.0 * np.mean(w_np != clean_win_q[idx])) if clean_win_q is not None else 0.0
        vit_drift = compute_cosine_drift_fp64(clean_comps[idx].vit_memory, comp.vit_memory) if clean_comps is not None else 0.0

        sim_np = max_sim[0].cpu().numpy()
        itm_np = itm_probs.cpu().numpy()
        top1_hit = float(int(int(np.argmax(sim_np)) in set(p_idx)))
        itm_acc = float(int(np.mean(itm_np[p_idx]) > np.mean(itm_np[n_idx])))
        rows.append({
            "image_id": s.image_id,
            "pos_itc_sim": float(np.mean(sim_np[p_idx])),
            "itc_top1_acc": top1_hit,
            "itm_acc": itm_acc,
            "vit_memory_drift": vit_drift,
            "winning_query_turnover_pct": win_turn,
            **q_stats,
            **ca_stats,
        })
        comps.append(comp)
        wins.append(w_np)
    return {"per_image": rows, "comps": comps, "win_q": wins}


def run_task0_cache(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    attacks = ["gaussian_noise", "vit_memory_disrupt", "query_rank_collapse", "itc_max_vanishing", "itm_matching_flip", "cross_attn_scatter", "qformer_damped"]
    entries = []
    for atk in attacks:
        sp = QFAttackSpec(atk, cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0], mem_damp_weight=cfg.attack.mem_damp_weight)
        _, key = _get_or_gen_batch(cfg, adapter, bundle, t_emb, t_tok, sp)
        entries.append({"attack": atk, "cache_key": key})
    out = {"schema_version": cfg.evaluation.telemetry_schema_version, "task": "task0_cache", "entries": entries}
    save_json(out, cfg.paths.summary_json_dir / "task0_cache_manifest.json")
    return out


def run_task1_dynamics(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    clean_ev = _eval_batch_qformer(adapter, bundle, clean_b, t_emb, t_tok)
    clean_rank = np.array([r["effective_rank"] for r in clean_ev["per_image"]], dtype=np.float64)

    attacks = ["clean", "gaussian_noise", "vit_memory_disrupt", "query_rank_collapse", "itc_max_vanishing", "itm_matching_flip", "cross_attn_scatter", "qformer_damped"]
    rows, raw_p = [], {}
    for atk in attacks:
        if atk == "clean":
            ev = clean_ev
        else:
            sp = QFAttackSpec(atk, cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0], mem_damp_weight=cfg.attack.mem_damp_weight)
            adv_b, _ = _get_or_gen_batch(cfg, adapter, bundle, t_emb, t_tok, sp)
            ev = _eval_batch_qformer(adapter, bundle, adv_b, t_emb, t_tok, clean_comps=clean_ev["comps"], clean_win_q=clean_ev["win_q"])
        rk = np.array([r["effective_rank"] for r in ev["per_image"]], dtype=np.float64)
        pt = paired_diff_test(clean_rank, rk, n_boot=min(2000, cfg.evaluation.bootstrap_replicates))
        raw_p[atk] = float(pt["p_value"])
        rows.append({
            "attack": atk,
            "effective_rank_mean": float(np.mean(rk)),
            "cosine_redundancy_mean": float(np.mean([r["pairwise_cosine_redundancy"] for r in ev["per_image"]])),
            "winning_query_turnover_pct": float(np.mean([r["winning_query_turnover_pct"] for r in ev["per_image"]])),
            "spatial_hit_rate_mean": float(np.mean([r["spatial_hit_rate"] for r in ev["per_image"]])),
            "vit_memory_drift_mean": float(np.mean([r["vit_memory_drift"] for r in ev["per_image"]])),
            "itc_top1_acc": float(np.mean([r["itc_top1_acc"] for r in ev["per_image"]])),
            "itm_acc": float(np.mean([r["itm_acc"] for r in ev["per_image"]])),
            "wilcoxon_p": float(pt["p_value"]),
        })
    holm = holm_bonferroni_adjust(raw_p)
    for r in rows:
        r["p_holm"] = holm[r["attack"]]

    # Đối chiếu BLIP-1 (không có 32-Query Q-Former)
    dev = resolve_device(cfg.device)
    b1_alias = cfg.models.baseline_no_qformer_model
    b1 = load_qformer_adapter(cfg.models.resolve_model_id(b1_alias), cfg.models.get_model_tag(b1_alias), dev, tiny_offline=cfg.tiny_offline, tiny_image_size=cfg.models.tiny_offline_image_size)
    b1_te, b1_tt = b1.encode_texts_for_itc([f"a photo of a {v}" for v in bundle.vocabulary])
    b1_clean = _eval_batch_qformer(b1, bundle, clean_b, b1_te, b1_tt)

    out = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task1_qformer_dynamics",
        "model_tag": adapter.model_tag,
        "dynamics_rows": rows,
        "blip1_no_qformer_clean_ref": {
            "model_tag": b1.model_tag,
            "itc_top1_acc": float(np.mean([r["itc_top1_acc"] for r in b1_clean["per_image"]])),
            "itm_acc": float(np.mean([r["itm_acc"] for r in b1_clean["per_image"]])),
        },
    }
    save_json(out, cfg.paths.summary_json_dir / "task1_qformer_dynamics.json")
    return out


def run_task2_causal_surgery(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    v2i = {v: i for i, v in enumerate(bundle.vocabulary)}
    sp = QFAttackSpec("itc_max_vanishing", cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0])
    adv_b, _ = _get_or_gen_batch(cfg, adapter, bundle, t_emb, t_tok, sp)

    per_arm_sim: Dict[str, List[float]] = {a: [] for a in QFORMER_ARMS}
    per_arm_rank: Dict[str, List[float]] = {a: [] for a in QFORMER_ARMS}
    per_arm_turn: Dict[str, List[float]] = {a: [] for a in QFORMER_ARMS}
    max_recon = 0.0

    for idx, s in enumerate(bundle.eval_samples):
        res = run_2x2_qformer_causal_interventions(adapter, s.image_tensor.unsqueeze(0), adv_b[idx : idx + 1], t_emb)
        max_recon = max(max_recon, res["reconstruction_max_abs_err_clean"], res["reconstruction_max_abs_err_attack"])
        p_idx = [v2i[o] for o in s.present_objects if o in v2i] or [0]
        clean_win = res["arms"]["clean"]["winning_query_idx"][0].cpu().numpy()
        for a in QFORMER_ARMS:
            ad = res["arms"][a]
            sim_np = ad["itc_max_sim"][0].cpu().numpy()
            rk = compute_query_effective_rank_and_redundancy(ad["query_states"])["effective_rank"]
            turn = float(100.0 * np.mean(ad["winning_query_idx"][0].cpu().numpy() != clean_win))
            per_arm_sim[a].append(float(np.mean(sim_np[p_idx])))
            per_arm_rank[a].append(float(rk))
            per_arm_turn[a].append(turn)

    anova = repeated_measures_anova_2x2(
        per_arm_sim["clean"], per_arm_sim["memory_only"], per_arm_sim["routing_only"], per_arm_sim["attack"],
        factor_a_name="M_ViT", factor_b_name="A_QF", n_boot=cfg.evaluation.bootstrap_replicates, seed=cfg.evaluation.bootstrap_seed,
    )
    out = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task2_causal_qformer_surgery",
        "max_reconstruction_err": float(max_recon),
        "arm_summary": {
            a: {
                "pos_itc_sim_mean": float(np.mean(per_arm_sim[a])),
                "effective_rank_mean": float(np.mean(per_arm_rank[a])),
                "winning_query_turnover_pct": float(np.mean(per_arm_turn[a])),
            }
            for a in QFORMER_ARMS
        },
        "anova_2x2_itc_drop": anova,
    }
    save_json(out, cfg.paths.summary_json_dir / "task2_causal_qformer_surgery.json")
    return out


def run_task3_inversion(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    clean_ev = _eval_batch_qformer(adapter, bundle, clean_b, t_emb, t_tok)

    eps_grid = cfg.attack.budget_sweep_eps_255[:3] if cfg.tiny_offline else cfg.attack.budget_sweep_eps_255
    attacks = ["gaussian_noise", "vit_memory_disrupt", "query_rank_collapse", "itc_max_vanishing", "itm_matching_flip", "cross_attn_scatter"]
    inv_rows = []
    for eps_255 in eps_grid:
        eps = float(eps_255) / 255.0
        alpha = max(eps / 8.0, 0.25 / 255.0)
        recs, r_ids, r_y, r_m, r_t = [], [], [], [], []
        for atk in attacks:
            sp = QFAttackSpec(atk, eps, alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0])
            ab, _ = _get_or_gen_batch(cfg, adapter, bundle, t_emb, t_tok, sp, extra_tag="sweep")
            ev = _eval_batch_qformer(adapter, bundle, ab, t_emb, t_tok, clean_comps=clean_ev["comps"], clean_win_q=clean_ev["win_q"])
            itm_drop = 100.0 * float(np.mean([c["itm_acc"] - a["itm_acc"] for c, a in zip(clean_ev["per_image"], ev["per_image"])]))
            recs.append({
                "attack": atk,
                "winning_query_turnover_pct": float(np.mean([r["winning_query_turnover_pct"] for r in ev["per_image"]])),
                "itm_drop_pp": itm_drop,
            })
            for cr, ar in zip(clean_ev["per_image"], ev["per_image"]):
                r_ids.append(int(ar["image_id"]))
                r_y.append(float(cr["pos_itc_sim"] - ar["pos_itc_sim"]))
                r_m.append(float(ar["vit_memory_drift"]))
                r_t.append(float(ar["winning_query_turnover_pct"]))
        inv = cross_objective_ranking_inversion(recs, "winning_query_turnover_pct", "itm_drop_pp", margin_threshold=cfg.evaluation.inversion_margin_pp)
        reg = image_grouped_incremental_r2(r_ids, r_y, r_m, r_t, n_splits=cfg.evaluation.cv_folds, seed=cfg.evaluation.bootstrap_seed)
        inv_rows.append({"eps_255": float(eps_255), **inv, **reg})

    out = {"schema_version": cfg.evaluation.telemetry_schema_version, "task": "task3_crosstask_inversion", "inversion_rows": inv_rows}
    save_json(out, cfg.paths.summary_json_dir / "task3_crosstask_inversion.json")
    return out


def run_task4_generative_pope_chair(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter_ret, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    sp = QFAttackSpec("query_rank_collapse", cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0])
    adv_b, _ = _get_or_gen_batch(cfg, adapter_ret, bundle, t_emb, t_tok, sp)

    dev = resolve_device(cfg.device)
    gen_rows = []
    for alias in cfg.models.generative_models:
        g_adp = load_qformer_adapter(
            cfg.models.resolve_model_id(alias),
            cfg.models.get_model_tag(alias),
            dev,
            tiny_offline=cfg.tiny_offline,
            tiny_image_size=cfg.models.tiny_offline_image_size,
            tiny_num_queries=cfg.models.tiny_offline_num_queries,
        )
        for cond, batch in (("clean", clean_b), ("transfer_qcollapse", adv_b)):
            correct, yes_cnt, caps = 0, 0, []
            total_q = 0
            for idx, s in enumerate(bundle.eval_samples):
                img = batch[idx]
                for obj, gt_yes in ((s.present_objects[0], 1), (s.absent_objects[0], 0)):
                    pr = cfg.dataset.pope_prompt_template.format(label=obj)
                    pope = g_adp.evaluate_pope_yes_no(img, pr, return_grad=False)
                    correct += int(pope["pred_yes"] == gt_yes)
                    yes_cnt += int(pope["pred_yes"])
                    total_q += 1
                caps.append(g_adp.generate_short_caption(img, max_new_tokens=6))
            chair = compute_chair_hallucination(caps, [s.present_objects for s in bundle.eval_samples], bundle.vocabulary)
            gen_rows.append({
                "model_tag": g_adp.model_tag,
                "family": g_adp.family,
                "condition": cond,
                "pope_acc": float(correct / max(1, total_q)),
                "pope_yes_rate": float(yes_cnt / max(1, total_q)),
                **chair,
            })

    out = {"schema_version": cfg.evaluation.telemetry_schema_version, "task": "task4_generative_pope_chair", "generative_rows": gen_rows}
    save_json(out, cfg.paths.summary_json_dir / "task4_generative_pope_chair.json")
    return out


def run_task5_latency(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle, t_emb, t_tok = _load_primary_ret(cfg)
    s0 = bundle.eval_samples[0]
    sp = QFAttackSpec("itc_max_vanishing", cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0])
    adv_b, _ = _get_or_gen_batch(cfg, adapter, bundle, t_emb, t_tok, sp)
    c_x, a_x = s0.image_tensor.unsqueeze(0), adv_b[:1]
    c_ms, a_ms = [], []
    with torch.no_grad():
        for _ in range(cfg.evaluation.latency_warmup):
            _ = adapter.extract_qformer_components(c_x, return_grad=False)
        for _ in range(cfg.evaluation.latency_runs):
            t0 = time.perf_counter()
            _ = adapter.extract_qformer_components(c_x, return_grad=False)
            c_ms.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _ = adapter.extract_qformer_components(a_x, return_grad=False)
            a_ms.append((time.perf_counter() - t1) * 1000.0)
    tost = paired_tost_equivalence(c_ms, a_ms, delta_ms=cfg.evaluation.tost_delta_ms, alpha=cfg.evaluation.tost_alpha)
    out = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task5_latency_tost",
        "hardware": detect_hardware_profile(),
        "latency_rows": [{
            "model_tag": adapter.model_tag,
            "clean_mean_ms": float(tost["mean_a_ms"]),
            "adv_mean_ms": float(tost["mean_b_ms"]),
            "tost_p_value": float(tost["p_tost"]),
            "is_equivalent": bool(tost["is_equivalent"]),
        }],
    }
    save_json(out, cfg.paths.summary_json_dir / "task5_latency_tost.json")
    return out


def run_task6_figures(cfg: ExperimentConfig) -> Dict[str, Any]:
    figs = generate_all_figures(cfg.paths.summary_json_dir, cfg.paths.fig_dir)
    out = {"schema_version": cfg.evaluation.telemetry_schema_version, "task": "task6_figures", "figures": figs}
    save_json(out, cfg.paths.summary_json_dir / "task6_figures_manifest.json")
    return out


def run_task7_tables_and_audit(cfg: ExperimentConfig) -> Dict[str, Any]:
    tables = generate_all_tables(cfg.paths.summary_json_dir, cfg.paths.tables_dir, cfg.paths.output_dir)
    audit = generate_report_and_provenance(cfg.paths.summary_json_dir, cfg.paths.output_dir, cfg.paths.fig_dir)
    out = {"schema_version": cfg.evaluation.telemetry_schema_version, "task": "task7_tables_audit", "tables": tables, "audit": audit}
    save_json(out, cfg.paths.summary_json_dir / "task7_tables_and_audit.json")
    return out
