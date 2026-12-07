# -*- coding: utf-8 -*-
"""
Task 9 (Paper 5): Reviewer Audit Suite (PGD Multi-Restart Convergence, 5-Seed Stability,
Auto Experiment Report, SHA-256 Provenance Manifest & Verification).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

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
from paper_5_grounding_dino_security.tools.provenance_audit import (
    build_provenance_manifest,
    generate_experiment_report,
    verify_provenance_manifest,
)
from paper_5_grounding_dino_security.utils.io_helpers import save_json
from paper_5_grounding_dino_security.utils.stats import compute_icc_2_1


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    adapter, bundle = build_detector_and_data(cfg)
    regime = "mixed_pos_neg"
    audit_samples = bundle.eval_samples[: min(len(bundle.eval_samples), 3 if cfg.tiny_offline else 40)]

    steps_grid = cfg.attack.convergence_steps[:2] if cfg.tiny_offline else cfg.attack.convergence_steps
    restarts_grid = cfg.attack.convergence_restarts[:2] if cfg.tiny_offline else cfg.attack.convergence_restarts
    conv_rows: List[Dict[str, Any]] = []

    for st in steps_grid:
        for rs in restarts_grid:
            sp = OVAttackSpec(
                attack_name="lgs_fab",
                epsilon=cfg.attack.epsilon,
                alpha=cfg.attack.alpha,
                steps=int(st),
                restarts=int(rs),
                seed=cfg.attack.seeds[0],
                k_bg_encoder=cfg.attack.k_bg_encoder,
            )
            ab, _ = get_or_generate_ov_adv_batch(
                cfg, adapter, audit_samples, bundle.vocabulary, regime, sp, extra_tag=f"conv_r{rs}"
            )
            ev = evaluate_detector_on_batch(cfg, adapter, audit_samples, ab, bundle.vocabulary, regime)
            conv_rows.append({
                "pgd_steps": int(st),
                "restarts": int(rs),
                "phantom_mean": float(np.mean([r["total_phantoms"] for r in ev["per_image"]])),
                "asr_1_pct": 100.0 * float(np.mean([r["is_asr_1"] for r in ev["per_image"]])),
            })

    stab_seeds = cfg.attack.stability_seeds[:3] if cfg.tiny_offline else cfg.attack.stability_seeds
    vecs: List[np.ndarray] = []
    for s in stab_seeds:
        sp_s = OVAttackSpec(
            attack_name="lgs_fab",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=int(s),
            k_bg_encoder=cfg.attack.k_bg_encoder,
        )
        ab_s, _ = get_or_generate_ov_adv_batch(
            cfg, adapter, audit_samples, bundle.vocabulary, regime, sp_s, extra_tag="stab"
        )
        ev_s = evaluate_detector_on_batch(cfg, adapter, audit_samples, ab_s, bundle.vocabulary, regime)
        vecs.append(np.array([r["total_phantoms"] for r in ev_s["per_image"]], dtype=np.float64))

    mat = np.stack(vecs, axis=1)
    means = [float(np.mean(v)) for v in vecs]
    stability = {
        "seeds": [int(s) for s in stab_seeds],
        "seed_means": means,
        "mean": float(np.mean(means)),
        "sd": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
        "icc_2_1": compute_icc_2_1(mat),
    }

    report_p = generate_experiment_report(
        cfg.paths.summary_json_dir, cfg.paths.output_dir / "EXPERIMENT_RESULTS_REPORT.md"
    )
    payload: Dict[str, Any] = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task9_reviewer_audit_and_report",
        "model_tag": adapter.model_tag,
        "pgd_convergence": conv_rows,
        "multiseed_stability": stability,
        "report_path": str(report_p),
    }
    save_json(payload, cfg.paths.audit_dir / "reviewer_audit_summary.json")

    manifest_p = cfg.paths.audit_dir / "provenance_manifest.json"
    build_provenance_manifest(cfg.paths.output_dir, cfg.paths.fig_dir, manifest_p)
    payload["provenance_verification"] = verify_provenance_manifest(manifest_p)
    save_json(payload, cfg.paths.summary_json_dir / "task9_reviewer_audit.json")
    return payload


if __name__ == "__main__":
    parser = build_common_argparser("Paper 5 Task 9: Reviewer Audit, Report & Provenance")
    run_task(config_from_args(parser.parse_args()))
