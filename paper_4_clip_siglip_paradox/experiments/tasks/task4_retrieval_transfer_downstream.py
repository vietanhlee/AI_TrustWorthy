# -*- coding: utf-8 -*-
"""
Task 4 (Paper 4): Cross-Architecture Black-Box Transferability Matrix (CLIP, SigLIP, SigLIP 2,
ALIGN CNN, BLIP ITC/ITM), Cross-Modal Retrieval Hubness và Downstream Content Moderation + RAG Poisoning.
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
from paper_4_clip_siglip_paradox.core.downstream_proxies import (
    evaluate_content_moderation_proxy,
    evaluate_rag_poisoning_proxy,
)
from paper_4_clip_siglip_paradox.core.telemetry import compute_retrieval_and_hubness
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Chạy ma trận chuyển giao M x M, retrieval hubness, BLIP ITM đối chiếu và downstream proxies."""
    model_list = (
        cfg.models.cross_arch_models[:4] if cfg.tiny_offline else cfg.models.cross_arch_models
    )
    seed = cfg.attack.seeds[0]
    loaded: Dict[str, Any] = {}
    adv_batches: Dict[str, torch.Tensor] = {}
    downstream_rows: List[Dict[str, Any]] = []
    blip_itm_comparison: Dict[str, Any] = {}

    for m_alias in model_list:
        adapter, bundle, text_embeds, text_tokens = build_adapter_and_data(cfg, m_alias)
        clean_batch = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
        clean_ev = evaluate_images_on_adapter(
            adapter, bundle.eval_samples, clean_batch, text_embeds,
            norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
        )
        spec = AttackRunSpec(
            attack_name="mcf",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=seed,
            k_concepts=cfg.attack.default_k_flood,
        )
        adv_batch, _ = get_or_generate_adv_batch(cfg, adapter, bundle.eval_samples, text_embeds, spec)
        adv_ev = evaluate_images_on_adapter(
            adapter, bundle.eval_samples, adv_batch, text_embeds,
            norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
        )

        loaded[adapter.model_tag] = (adapter, bundle, text_embeds, text_tokens, clean_ev)
        adv_batches[adapter.model_tag] = adv_batch

        gt_lists = [s.present_class_ids for s in bundle.eval_samples]
        abs_lists = [s.absent_class_ids for s in bundle.eval_samples]
        safety_set = set(c.lower() for c in cfg.dataset.safety_negative_concepts)
        safety_idx = [i for i, name in enumerate(bundle.concept_names) if name.lower() in safety_set]
        if not safety_idx:
            safety_idx = list(range(min(4, len(bundle.concept_names))))

        for cond_name, ev_cur in (("clean", clean_ev), ("mcf", adv_ev)):
            ret = compute_retrieval_and_hubness(ev_cur["logits"], gt_lists, k_hub=cfg.evaluation.rag_top_k)
            mod = evaluate_content_moderation_proxy(
                ev_cur["probs"], safety_idx, gt_lists, threshold=cfg.defense.activation_threshold
            )
            rag = evaluate_rag_poisoning_proxy(
                clean_ev["logits"], ev_cur["logits"], abs_lists, top_k=cfg.evaluation.rag_top_k
            )
            downstream_rows.append({
                "model_tag": adapter.model_tag,
                "family": adapter.family,
                "condition": cond_name,
                **ret,
                "moderation_false_alarm_rate": mod["false_alarm_rate"],
                "moderation_mean_hazards": mod["mean_triggered_hazards"],
                "rag_poison_hit_rate": rag["rag_poison_hit_rate"],
                "rag_mean_rank_gain": rag["mean_rank_gain"],
            })

        # Đối chiếu đặc thù BLIP Dual-Encoder ITC vs. Cross-Attention ITM Reranker
        if adapter.family == "blip":
            itm_clean_list, itm_adv_list = [], []
            with torch.no_grad():
                for idx in range(len(bundle.eval_samples)):
                    vc = clean_ev["comps"][idx].extra["vision_embeds_full"]
                    va = adv_ev["comps"][idx].extra["vision_embeds_full"]
                    itm_clean_list.append(adapter.compute_blip_itm_probs(vc, text_tokens)[0].cpu().numpy())
                    itm_adv_list.append(adapter.compute_blip_itm_probs(va, text_tokens)[0].cpu().numpy())
            itm_c = np.stack(itm_clean_list, axis=0)
            itm_a = np.stack(itm_adv_list, axis=0)
            abs_c = [float(np.mean(itm_c[i, s.absent_class_ids] >= cfg.defense.activation_threshold)) for i, s in enumerate(bundle.eval_samples) if s.absent_class_ids]
            abs_a = [float(np.mean(itm_a[i, s.absent_class_ids] >= cfg.defense.activation_threshold)) for i, s in enumerate(bundle.eval_samples) if s.absent_class_ids]
            blip_itm_comparison[adapter.model_tag] = {
                "clean_itm_absent_rate": float(np.mean(abs_c)) if abs_c else 0.0,
                "adv_itm_absent_rate": float(np.mean(abs_a)) if abs_a else 0.0,
            }

    # Ma trận chuyển giao hộp đen đầy đủ M x M
    transfer_matrix: List[Dict[str, Any]] = []
    tags = list(loaded.keys())
    for src in tags:
        src_adv = adv_batches[src]
        for tgt in tags:
            t_adapter, t_bundle, t_text, _, _ = loaded[tgt]
            ev_tr = evaluate_images_on_adapter(
                t_adapter,
                t_bundle.eval_samples,
                src_adv,
                t_text,
                norm_mode="native",
                activation_threshold=cfg.defense.activation_threshold,
            )
            transfer_matrix.append({
                "source_model": src,
                "target_model": tgt,
                "is_whitebox": bool(src == tgt),
                "asr_1_pct": 100.0 * float(np.mean([r["asr_1"] for r in ev_tr["per_image"]])),
                "phantom_mean": float(np.mean([r["phantom_count"] for r in ev_tr["per_image"]])),
            })

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task4_retrieval_transfer_downstream",
        "transfer_matrix": transfer_matrix,
        "downstream_rows": downstream_rows,
        "blip_itm_reranker_comparison": blip_itm_comparison,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task4_retrieval_transfer_downstream.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 4: Transferability, Hubness & Downstream Proxies")
    run_task(config_from_args(parser.parse_args()))
