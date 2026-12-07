# -*- coding: utf-8 -*-
"""
Task 9 (Paper 4): Reviewer Audit Suite (PGD Multi-Restart Convergence, 5-Seed Stability,
Auto Experiment Results Report, SHA-256 Provenance Manifest & Verification).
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
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.tools.provenance_audit import (
    build_provenance_manifest,
    generate_experiment_report,
    verify_provenance_manifest,
)
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json
from paper_4_clip_siglip_paradox.utils.stats import compute_icc_2_1


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Chạy PGD convergence check, 5-seed stability, sinh báo cáo .md và kiểm toán SHA-256."""
    target_alias = next(
        (m for m in cfg.models.primary_models if "siglip" in m.lower()),
        cfg.models.primary_models[0],
    )
    adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, target_alias)
    audit_samples = bundle.eval_samples[: min(len(bundle.eval_samples), 4 if cfg.tiny_offline else 50)]

    steps_grid = cfg.attack.convergence_steps[:2] if cfg.tiny_offline else cfg.attack.convergence_steps
    restarts_grid = cfg.attack.convergence_restarts[:2] if cfg.tiny_offline else cfg.attack.convergence_restarts

    # 1) PGD Convergence Audit (T x Restarts)
    conv_rows: List[Dict[str, Any]] = []
    for steps in steps_grid:
        for restarts in restarts_grid:
            spec = AttackRunSpec(
                attack_name="mcf",
                epsilon=cfg.attack.epsilon,
                alpha=cfg.attack.alpha,
                steps=int(steps),
                restarts=int(restarts),
                seed=cfg.attack.seeds[0],
                k_concepts=cfg.attack.default_k_flood,
            )
            adv_b, _ = get_or_generate_adv_batch(cfg, adapter, audit_samples, text_embeds, spec, extra_tag=f"conv_r{restarts}")
            ev = evaluate_images_on_adapter(
                adapter, audit_samples, adv_b, text_embeds,
                norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
            )
            conv_rows.append({
                "pgd_steps": int(steps),
                "restarts": int(restarts),
                "phantom_mean": float(np.mean([r["phantom_count"] for r in ev["per_image"]])),
                "asr_1_pct": 100.0 * float(np.mean([r["asr_1"] for r in ev["per_image"]])),
            })

    # 2) Multi-Seed Stability Audit (5 seeds)
    stab_seeds = cfg.attack.stability_seeds[:3] if cfg.tiny_offline else cfg.attack.stability_seeds
    per_seed_vectors: List[np.ndarray] = []
    for s in stab_seeds:
        spec_s = AttackRunSpec(
            attack_name="mcf",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=int(s),
            k_concepts=cfg.attack.default_k_flood,
        )
        adv_s, _ = get_or_generate_adv_batch(cfg, adapter, audit_samples, text_embeds, spec_s, extra_tag="stab")
        ev_s = evaluate_images_on_adapter(
            adapter, audit_samples, adv_s, text_embeds,
            norm_mode="native", activation_threshold=cfg.defense.activation_threshold,
        )
        per_seed_vectors.append(np.array([r["phantom_count"] for r in ev_s["per_image"]], dtype=np.float64))

    mat = np.stack(per_seed_vectors, axis=1)
    seed_means = [float(np.mean(v)) for v in per_seed_vectors]
    stability = {
        "seeds": [int(s) for s in stab_seeds],
        "seed_means": seed_means,
        "mean": float(np.mean(seed_means)),
        "sd": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "icc_2_1": compute_icc_2_1(mat),
    }

    # 3) Sinh báo cáo tổng hợp & kiểm toán SHA-256 Provenance
    report_path = generate_experiment_report(
        cfg.paths.summary_json_dir,
        cfg.paths.output_dir / "EXPERIMENT_RESULTS_REPORT.md",
    )
    audit_payload = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task9_reviewer_audit_and_report",
        "model_tag": adapter.model_tag,
        "pgd_convergence": conv_rows,
        "multiseed_stability": stability,
        "report_path": str(report_path),
    }
    save_json(audit_payload, cfg.paths.audit_dir / "reviewer_audit_summary.json")

    manifest_path = cfg.paths.audit_dir / "provenance_manifest.json"
    build_provenance_manifest(cfg.paths.output_dir, cfg.paths.fig_dir, manifest_path)
    verification = verify_provenance_manifest(manifest_path)
    audit_payload["provenance_verification"] = verification
    save_json(audit_payload, cfg.paths.summary_json_dir / "task9_reviewer_audit.json")
    return audit_payload


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 9: Reviewer Audit, Report & Provenance")
    run_task(config_from_args(parser.parse_args()))
