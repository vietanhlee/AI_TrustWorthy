# -*- coding: utf-8 -*-
"""Task 6 (Paper 4): Edge Latency Profiler, Paired TOST Timing Invariance & Isolated HHG Overhead."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.attacks.semantic_attacks import AttackRunSpec
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.defenses.hubness_guardrail import HypersphericalHubnessGuardrail
from paper_4_clip_siglip_paradox.experiments.runner_helpers import (
    build_adapter_and_data,
    evaluate_images_on_adapter,
    get_or_generate_adv_batch,
)
from paper_4_clip_siglip_paradox.utils.device import detect_hardware_profile
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json
from paper_4_clip_siglip_paradox.utils.stats import paired_tost_equivalence


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Đo độ trễ Batch-1 Clean vs. Attack (Paired TOST) và overhead cô lập của HHG."""
    latency_rows: List[Dict[str, Any]] = []
    n_warmup = cfg.evaluation.latency_warmup
    n_runs = cfg.evaluation.latency_runs
    hw = detect_hardware_profile()

    for model_alias in cfg.models.primary_models:
        adapter, bundle, text_embeds, _ = build_adapter_and_data(cfg, model_alias)
        sample0 = bundle.eval_samples[0]
        clean_x = sample0.image_tensor.unsqueeze(0)
        spec = AttackRunSpec(
            attack_name="mcf",
            epsilon=cfg.attack.epsilon,
            alpha=cfg.attack.alpha,
            steps=cfg.attack.pgd_steps,
            seed=cfg.attack.seeds[0],
            k_concepts=cfg.attack.default_k_flood,
        )
        adv_batch, _ = get_or_generate_adv_batch(cfg, adapter, [sample0], text_embeds, spec)
        adv_x = adv_batch[:1]

        with torch.no_grad():
            # Warmup
            for _ in range(n_warmup):
                _ = adapter.extract_vision_components(clean_x, return_grad=False)
            _sync(adapter.device)

            clean_ms: List[float] = []
            adv_ms: List[float] = []
            for _ in range(n_runs):
                _sync(adapter.device)
                t0 = time.perf_counter()
                c_out = adapter.extract_vision_components(clean_x, return_grad=False)
                _ = adapter.compute_logits(c_out.global_embed, text_embeds)
                _sync(adapter.device)
                clean_ms.append((time.perf_counter() - t0) * 1000.0)

                _sync(adapter.device)
                t1 = time.perf_counter()
                a_out = adapter.extract_vision_components(adv_x, return_grad=False)
                _ = adapter.compute_logits(a_out.global_embed, text_embeds)
                _sync(adapter.device)
                adv_ms.append((time.perf_counter() - t1) * 1000.0)

        tost = paired_tost_equivalence(
            clean_ms, adv_ms, delta_ms=cfg.evaluation.tost_delta_ms, alpha=cfg.evaluation.tost_alpha
        )

        # Đo overhead cô lập của HHG trên CPU (post-processing)
        cal_batch = torch.stack([s.image_tensor for s in bundle.cal_samples], dim=0)
        cal_ev = evaluate_images_on_adapter(adapter, bundle.cal_samples, cal_batch, text_embeds)
        t_np = text_embeds.detach().cpu().numpy()
        text_sim = np.matmul(t_np, t_np.T)
        hhg = HypersphericalHubnessGuardrail(
            target_fpr=cfg.defense.target_fpr,
            activation_threshold=cfg.defense.activation_threshold,
        )
        hhg.fit_calibration(cal_ev["logits"], cal_ev["probs"], cal_ev["embeds"], t_np)

        hhg_times: List[float] = []
        for _ in range(max(20, n_runs)):
            t_s = time.perf_counter()
            hhg.mitigate_probs(cal_ev["logits"][0], cal_ev["probs"][0], text_sim)
            hhg_times.append((time.perf_counter() - t_s) * 1000.0)

        latency_rows.append({
            "model_tag": adapter.model_tag,
            "clean_mean_ms": float(tost["mean_a_ms"]),
            "adv_mean_ms": float(tost["mean_b_ms"]),
            "mean_diff_ms": float(tost["mean_diff_ms"]),
            "tost_p_value": float(tost["p_tost"]),
            "is_equivalent": bool(tost["is_equivalent"]),
            "p95_clean_ms": float(tost["p95_a_ms"]),
            "p95_adv_ms": float(tost["p95_b_ms"]),
            "hhg_overhead_ms": float(np.mean(hhg_times)),
            "hhg_p95_ms": float(np.percentile(hhg_times, 95)),
        })

    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task6_latency_profiler",
        "hardware": hw,
        "latency_rows": latency_rows,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task6_latency_profiler.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 6: Edge Latency & Paired TOST Profiler")
    run_task(config_from_args(parser.parse_args()))
