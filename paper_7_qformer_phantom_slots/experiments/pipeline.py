# -*- coding: utf-8 -*-
"""Pipeline thực nghiệm Task 0..5, sinh bảng/hình/báo cáo & SHA-256 Audit (0% hardcode) cho Paper 7."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from paper_7_qformer_phantom_slots.attacks.split_slot_attacks import (
    P7_ATTACK_REGISTRY,
    SplitSlotAttackSpec,
    generate_split_slot_adversarial,
)
from paper_7_qformer_phantom_slots.core.adapters import load_qformer_adapter
from paper_7_qformer_phantom_slots.core.adv_cache import AdversarialCacheManager
from paper_7_qformer_phantom_slots.core.config import ExperimentConfig
from paper_7_qformer_phantom_slots.core.dataset_loader import load_qformer_dataset
from paper_7_qformer_phantom_slots.defenses.consensus_guardrail import (
    InterQueryConsensusGuardrail,
    preprocess_blur,
    preprocess_jpeg,
)
from paper_7_qformer_phantom_slots.utils.device import detect_hardware_profile, resolve_device
from paper_7_qformer_phantom_slots.utils.io_helpers import compute_sha256_file, load_json, save_csv, save_json
from paper_7_qformer_phantom_slots.utils.stats import compute_detector_roc_metrics, exact_mcnemar_test, holm_bonferroni_adjust


def _req(m: Dict[str, Any], k: str) -> Any:
    if k not in m or m[k] is None:
        raise KeyError(f"Thiếu khóa bắt buộc '{k}' trong Paper 7.")
    return m[k]


def run_all_p7_tasks(cfg: ExperimentConfig) -> Dict[str, Any]:
    cfg.paths.ensure_dirs()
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
    v2i = {v: i for i, v in enumerate(bundle.vocabulary)}
    mgr = AdversarialCacheManager(cfg.paths.cache_dir)

    # Task 1: Two-Stage Retrieval Bypass & Split-Slot Benchmark
    bench_rows, raw_p = [], {}
    clean_b = torch.stack([s.image_tensor for s in bundle.eval_samples], dim=0)
    adv_cache: Dict[str, torch.Tensor] = {}

    def _eval_two_stage(batch: torch.Tensor, atk_name: str):
        itc_hits, itm_hits, clean_pres_sims = [], [], []
        q_states_list, per_q_list = [], []
        for idx, s in enumerate(bundle.eval_samples):
            tgt_idx = v2i.get(s.absent_objects[0], 0)
            pos_idx = v2i.get(s.present_objects[0], 0)
            comp = adapter.extract_qformer_components(batch[idx : idx + 1], return_grad=False)
            max_sim, _, per_q = adapter.compute_itc_per_query_and_max(comp.query_proj_embeds, t_emb)
            itm_p, _ = adapter.compute_itm_probabilities(comp.vit_memory, t_tok)

            top_k = min(cfg.defense.itc_top_k, max_sim.shape[1])
            itc_topk = set(torch.topk(max_sim[0], top_k).indices.cpu().tolist())
            itc_pass = int(tgt_idx in itc_topk)
            itm_pass = int(itc_pass and float(itm_p[tgt_idx].item()) >= cfg.defense.itm_threshold)
            itc_hits.append(itc_pass)
            itm_hits.append(itm_pass)
            clean_pres_sims.append(float(max_sim[0, pos_idx].item()))
            q_states_list.append(comp.query_states)
            per_q_list.append(per_q[0, :, tgt_idx].cpu().numpy())
        return {
            "itc_bypass": np.asarray(itc_hits, dtype=np.int64),
            "two_stage_bypass": np.asarray(itm_hits, dtype=np.int64),
            "pos_sim": np.asarray(clean_pres_sims, dtype=np.float64),
            "q_states": q_states_list,
            "per_q": per_q_list,
        }

    clean_res = _eval_two_stage(clean_b, "clean")
    for atk in ("clean", *P7_ATTACK_REGISTRY):
        if atk == "clean":
            res = clean_res
        else:
            key = mgr.build_cache_key(adapter.model_tag, atk, cfg.attack.epsilon, cfg.attack.pgd_steps, cfg.attack.seeds[0], f"n{len(bundle.eval_samples)}")
            if mgr.exists(key):
                _, adv_b, _ = mgr.load(key, verify_sha256=True)
            else:
                adv_list = []
                for s in bundle.eval_samples:
                    tgt_idx = v2i.get(s.absent_objects[0], 0)
                    sp = SplitSlotAttackSpec(atk, cfg.attack.epsilon, cfg.attack.alpha, cfg.attack.pgd_steps, cfg.attack.seeds[0], cfg.attack.k_hijack_slots, cfg.attack.preserve_weight, cfg.attack.adaptive_consensus_weight)
                    xa, _ = generate_split_slot_adversarial(adapter, s, t_emb, t_tok, tgt_idx, sp)
                    adv_list.append(xa)
                adv_b = torch.stack(adv_list, dim=0)
                mgr.save(key, [s.image_id for s in bundle.eval_samples], adv_b, {"attack": atk})
            adv_cache[atk] = adv_b
            res = _eval_two_stage(adv_b, atk)
        mcn = exact_mcnemar_test(clean_res["two_stage_bypass"], res["two_stage_bypass"])
        raw_p[atk] = float(mcn["p_value"])
        bench_rows.append({
            "attack": atk,
            "itc_bypass_pct": 100.0 * float(np.mean(res["itc_bypass"])),
            "two_stage_bypass_pct": 100.0 * float(np.mean(res["two_stage_bypass"])),
            "pos_itc_preservation": float(np.mean(res["pos_sim"])),
            "mcnemar_p": float(mcn["p_value"]),
        })
    holm = holm_bonferroni_adjust(raw_p)
    for r in bench_rows:
        r["p_holm"] = holm[r["attack"]]

    # Task 2: Guardrail Calibration trên cal_samples độc lập + ROC vs Split-Slot & Adaptive
    cal_qs, cal_pq = [], []
    with torch.no_grad():
        for s in bundle.cal_samples:
            tgt_idx = v2i.get(s.absent_objects[0], 0)
            c = adapter.extract_qformer_components(s.image_tensor.unsqueeze(0), return_grad=False)
            _, _, pq = adapter.compute_itc_per_query_and_max(c.query_proj_embeds, t_emb)
            cal_qs.append(c.query_states)
            cal_pq.append(pq[0, :, tgt_idx].cpu().numpy())

    iqc = InterQueryConsensusGuardrail(target_fpr=cfg.defense.target_fpr)
    iqc.fit_calibration(cal_qs, cal_pq)
    c_scores = [iqc.score_anomaly(qs, pq)["score"] for qs, pq in zip(clean_res["q_states"], clean_res["per_q"])]

    split_ev = _eval_two_stage(adv_cache["split_slot_hijack"], "split_slot_hijack")
    adapt_ev = _eval_two_stage(adv_cache["adaptive_consensus_hijack"], "adaptive_consensus_hijack")
    roc_split = compute_detector_roc_metrics(c_scores, [iqc.score_anomaly(qs, pq)["score"] for qs, pq in zip(split_ev["q_states"], split_ev["per_q"])], target_fpr=cfg.defense.target_fpr, n_boot=min(300, cfg.evaluation.bootstrap_replicates))
    roc_adapt = compute_detector_roc_metrics(c_scores, [iqc.score_anomaly(qs, pq)["score"] for qs, pq in zip(adapt_ev["q_states"], adapt_ev["per_q"])], target_fpr=cfg.defense.target_fpr, n_boot=min(300, cfg.evaluation.bootstrap_replicates))

    # Baselines JPEG & Blur trên split_slot_hijack
    jpeg_b = torch.stack([preprocess_jpeg(adv_cache["split_slot_hijack"][i], cfg.defense.jpeg_quality) for i in range(len(bundle.eval_samples))], dim=0)
    blur_b = torch.stack([preprocess_blur(adv_cache["split_slot_hijack"][i], cfg.defense.gaussian_blur_sigma) for i in range(len(bundle.eval_samples))], dim=0)
    jpeg_res = _eval_two_stage(jpeg_b, "jpeg")
    blur_res = _eval_two_stage(blur_b, "blur")

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "hardware": detect_hardware_profile(),
        "benchmark_rows": bench_rows,
        "guardrail_roc": {"vs_split_slot": roc_split, "vs_adaptive_consensus": roc_adapt},
        "preproc_mitigation": {
            "jpeg_two_stage_bypass_pct": 100.0 * float(np.mean(jpeg_res["two_stage_bypass"])),
            "blur_two_stage_bypass_pct": 100.0 * float(np.mean(blur_res["two_stage_bypass"])),
        },
    }
    save_json(summary, cfg.paths.summary_json_dir / "paper7_summary.json")

    # Export Tables & Figures (Zero-Hardcode)
    save_csv(bench_rows, cfg.paths.tables_dir / "table1_split_slot_bypass.csv")
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    xs = np.arange(len(bench_rows))
    ax.bar(xs - 0.18, [float(_req(r, "itc_bypass_pct")) for r in bench_rows], width=0.35, label="ITC Top-K Bypass", color="#3182CE")
    ax.bar(xs + 0.18, [float(_req(r, "two_stage_bypass_pct")) for r in bench_rows], width=0.35, label="Two-Stage (ITC+ITM) Bypass", color="#C53030")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["attack"] for r in bench_rows], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Bypass Rate (%)")
    ax.set_title("Q-Former Split-Slot Hijacking & Two-Stage Retrieval Bypass")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.savefig(cfg.paths.fig_dir / "fig1_split_slot_bypass.pdf", bbox_inches="tight")
    fig.savefig(cfg.paths.fig_dir / "fig1_split_slot_bypass.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    rep_p = cfg.paths.output_dir / "EXPERIMENT_RESULTS_REPORT.md"
    rep_lines = ["# Paper 7 Results Report", f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`", f"- IQC Guardrail AUROC vs Split-Slot: `{roc_split['auroc']:.3f}`", f"- IQC Guardrail AUROC vs Adaptive Consensus: `{roc_adapt['auroc']:.3f}`"]
    rep_p.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    mp = cfg.paths.audit_dir / "provenance_manifest.json"
    arts = [{"path": str(p.resolve()), "sha256": compute_sha256_file(p)} for base in (cfg.paths.output_dir, cfg.paths.fig_dir) for p in sorted(base.rglob("*")) if p.is_file() and p.resolve() != mp.resolve()]
    save_json({"artifacts": arts}, mp)
    verified = all(Path(a["path"]).exists() and compute_sha256_file(Path(a["path"])) == a["sha256"] for a in load_json(mp)["artifacts"])
    return {"summary": summary, "provenance_verified": verified}
