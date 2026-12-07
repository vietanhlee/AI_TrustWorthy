# -*- coding: utf-8 -*-
"""Pipeline thực nghiệm Paper 8: 2x2 Causal Token Pruning Surgery & Selective Blindness Across 3 Edge MLLMs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from paper_8_token_pruning_mechanism.attacks.eviction_attacks import (
    EvictionAttackSpec,
    P8_ATTACK_REGISTRY,
    generate_eviction_adversarial,
)
from paper_8_token_pruning_mechanism.core.adapters import (
    build_tiny_offline_edge_mllm,
    load_pretrained_edge_mllm,
    run_2x2_token_pruning_surgery,
)
from paper_8_token_pruning_mechanism.core.config import ExperimentConfig
from paper_8_token_pruning_mechanism.core.dataset_loader import load_qformer_dataset
from paper_8_token_pruning_mechanism.core.token_pruners import (
    compute_gt_token_eviction_rate,
    compute_token_saliency_scores,
    prune_visual_tokens,
)
from paper_8_token_pruning_mechanism.utils.device import detect_hardware_profile, resolve_device
from paper_8_token_pruning_mechanism.utils.io_helpers import compute_sha256_file, load_json, save_csv, save_json
from paper_8_token_pruning_mechanism.utils.stats import repeated_measures_anova_2x2


def run_all_p8_tasks(cfg: ExperimentConfig) -> Dict[str, Any]:
    import gc

    cfg.paths.ensure_dirs()
    dev = resolve_device(cfg.device)
    model_rows, causal_rows, skipped_models = [], [], []

    for alias in cfg.models.cross_arch_models:
        resolved = cfg.models.resolve_model_id(alias)
        tag = cfg.models.get_model_tag(alias)
        if cfg.tiny_offline:
            adapter = build_tiny_offline_edge_mllm(resolved, tag, dev, cfg.models.tiny_offline_image_size)
        else:
            try:
                adapter = load_pretrained_edge_mllm(resolved, tag, dev)
            except Exception as exc:
                skipped_models.append({"model_id": resolved, "model_tag": tag, "reason": str(exc)})
                print(f"[Paper 8] Skip model '{resolved}' ({tag}): {exc}")
                continue
        bundle = load_qformer_dataset(cfg, image_size=adapter.image_size)

        # Sinh adversarial eviction batch
        adv_list = []
        for s in bundle.eval_samples:
            pr = cfg.dataset.pope_prompt_template.format(label=s.present_objects[0])
            sp = EvictionAttackSpec("adv_token_eviction", cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0])
            xa, _ = generate_eviction_adversarial(adapter, s.image_tensor, s.gt_boxes_xyxy, pr, sp, s.image_id)
            adv_list.append(xa)
        adv_b = torch.stack(adv_list, dim=0)

        # Đánh giá qua 5 cơ chế pruning
        for method in cfg.pruning.methods:
            evict_clean, evict_adv, acc_clean, acc_adv = [], [], [], []
            for idx, s in enumerate(bundle.eval_samples):
                pr = cfg.dataset.pope_prompt_template.format(label=s.present_objects[0])
                vc, ghw = adapter.extract_visual_tokens(s.image_tensor, return_grad=False)
                va, _ = adapter.extract_visual_tokens(adv_b[idx], return_grad=False)
                pc, ic = prune_visual_tokens(vc, compute_token_saliency_scores(vc), method=method, prune_ratio=cfg.pruning.default_prune_ratio)
                pa, ia = prune_visual_tokens(va, compute_token_saliency_scores(va), method=method, prune_ratio=cfg.pruning.default_prune_ratio)
                evict_clean.append(compute_gt_token_eviction_rate(ic, ghw, s.gt_boxes_xyxy))
                evict_adv.append(compute_gt_token_eviction_rate(ia, ghw, s.gt_boxes_xyxy))
                acc_clean.append(float(adapter.forward_llm_with_pruned_tokens(pc, pr)["pred_yes"] == 1))
                acc_adv.append(float(adapter.forward_llm_with_pruned_tokens(pa, pr)["pred_yes"] == 1))
            model_rows.append({
                "model_tag": tag,
                "pruning_method": method,
                "clean_gt_eviction_pct": 100.0 * float(np.mean(evict_clean)),
                "adv_gt_eviction_pct": 100.0 * float(np.mean(evict_adv)),
                "clean_pope_acc_pct": 100.0 * float(np.mean(acc_clean)),
                "adv_pope_acc_pct": 100.0 * float(np.mean(acc_adv)),
            })

        # Phẫu thuật nhân quả 2x2 (M_V x I_keep)
        y00, y10, y01, y11 = [], [], [], []
        for idx, s in enumerate(bundle.eval_samples):
            pr = cfg.dataset.pope_prompt_template.format(label=s.present_objects[0])
            res = run_2x2_token_pruning_surgery(
                adapter, s.image_tensor, adv_b[idx], pr,
                method=cfg.pruning.default_method, prune_ratio=cfg.pruning.default_prune_ratio,
            )
            y00.append(res["arms"]["clean"]["yes_prob"])
            y10.append(res["arms"]["feature_only"]["yes_prob"])
            y01.append(res["arms"]["eviction_only"]["yes_prob"])
            y11.append(res["arms"]["attack"]["yes_prob"])
        an = repeated_measures_anova_2x2(y00, y10, y01, y11, "M_V", "I_keep", n_boot=min(200, cfg.evaluation.bootstrap_replicates))
        causal_rows.append({
            "model_tag": tag,
            "eta_mv": float(an["main_M_V"]["partial_eta_sq"]),
            "eta_ikeep": float(an["main_I_keep"]["partial_eta_sq"]),
            "clean_yes_prob": float(np.mean(y00)),
            "eviction_only_yes_prob": float(np.mean(y01)),
            "feature_only_yes_prob": float(np.mean(y10)),
            "attack_yes_prob": float(np.mean(y11)),
        })
        del adapter
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summary = {"schema_version": cfg.evaluation.telemetry_schema_version, "hardware": detect_hardware_profile(), "pruning_rows": model_rows, "causal_2x2": causal_rows, "skipped_models": skipped_models}
    save_json(summary, cfg.paths.summary_json_dir / "paper8_summary.json")
    save_csv(model_rows, cfg.paths.tables_dir / "table1_token_eviction.csv")

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    xs = np.arange(len(causal_rows))
    ax.bar(xs - 0.15, [r["eta_mv"] for r in causal_rows], width=0.3, label="eta_p^2 (Visual Features M_V)", color="#3182CE")
    ax.bar(xs + 0.15, [r["eta_ikeep"] for r in causal_rows], width=0.3, label="eta_p^2 (Eviction Mask I_keep)", color="#DD6B20")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["model_tag"] for r in causal_rows], fontsize=8)
    ax.set_ylabel("Partial Eta-Squared")
    ax.set_title("2x2 Causal Token Pruning Surgery Across Edge MLLMs")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.savefig(cfg.paths.fig_dir / "fig1_causal_token_pruning.pdf", bbox_inches="tight")
    fig.savefig(cfg.paths.fig_dir / "fig1_causal_token_pruning.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    mp = cfg.paths.audit_dir / "provenance_manifest.json"
    arts = [{"path": str(p.resolve()), "sha256": compute_sha256_file(p)} for base in (cfg.paths.output_dir, cfg.paths.fig_dir) for p in sorted(base.rglob("*")) if p.is_file() and p.resolve() != mp.resolve()]
    save_json({"generated_utc": datetime.now(timezone.utc).isoformat(), "artifacts": arts}, mp)
    verified = all(Path(a["path"]).exists() and compute_sha256_file(Path(a["path"])) == a["sha256"] for a in load_json(mp)["artifacts"])
    return {"summary": summary, "provenance_verified": verified}
