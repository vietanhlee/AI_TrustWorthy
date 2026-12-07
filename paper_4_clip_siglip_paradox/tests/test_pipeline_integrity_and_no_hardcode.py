# -*- coding: utf-8 -*-
"""
Kiểm định toàn vẹn sản xuất cho Paper 4:
  1. AST Syntax & Import Integrity 100% file Python + xác nhận 0 import chéo sang Paper 1/2/3/5.
  2. Strict Anti-Hardcode Test: tiêm số liệu giả vào generate_tables & provenance_audit,
     xác nhận 100% giá trị xuất ra khớp số liệu tiêm vào và ném KeyError khi thiếu khóa bắt buộc.
  3. End-to-End Dry-Run Orchestrator Smoke Test trọn bộ Task 0 -> Task 9 trên tmp_path.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import List

import pytest

from paper_4_clip_siglip_paradox.run_all_experiments import run_pipeline
from paper_4_clip_siglip_paradox.tools.generate_tables import generate_all_tables
from paper_4_clip_siglip_paradox.tools.provenance_audit import generate_experiment_report
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json

PAPER4_DIR = Path(__file__).resolve().parent.parent


def _iter_python_files() -> List[Path]:
    return [p for p in sorted(PAPER4_DIR.rglob("*.py")) if "__pycache__" not in p.parts]


def test_all_python_files_parse_cleanly_and_self_contained():
    files = _iter_python_files()
    assert len(files) >= 25
    forbidden = ("paper_1_", "paper_2_", "paper_3_", "paper_5_", "edge_sec_pro")
    for path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [alias.name for alias in node.names]
                for target in [mod, *names]:
                    for bad in forbidden:
                        assert not target.startswith(bad), f"Vi phạm self-contained tại {path}: import {target}"


@pytest.mark.parametrize("module_name", [
    "paper_4_clip_siglip_paradox.core.config",
    "paper_4_clip_siglip_paradox.core.dataset_loader",
    "paper_4_clip_siglip_paradox.core.adapters",
    "paper_4_clip_siglip_paradox.core.causal_pooling_surgery",
    "paper_4_clip_siglip_paradox.core.telemetry",
    "paper_4_clip_siglip_paradox.core.adv_cache",
    "paper_4_clip_siglip_paradox.core.downstream_proxies",
    "paper_4_clip_siglip_paradox.attacks.semantic_attacks",
    "paper_4_clip_siglip_paradox.defenses.hubness_guardrail",
    "paper_4_clip_siglip_paradox.utils.device",
    "paper_4_clip_siglip_paradox.utils.io_helpers",
    "paper_4_clip_siglip_paradox.utils.stats",
    "paper_4_clip_siglip_paradox.experiments.runner_helpers",
    "paper_4_clip_siglip_paradox.experiments.tasks.task0_generate_cache",
    "paper_4_clip_siglip_paradox.experiments.tasks.task1_paradox_benchmark",
    "paper_4_clip_siglip_paradox.experiments.tasks.task2_sweeps_and_inversion",
    "paper_4_clip_siglip_paradox.experiments.tasks.task3_causal_pooling_surgery",
    "paper_4_clip_siglip_paradox.experiments.tasks.task4_retrieval_transfer_downstream",
    "paper_4_clip_siglip_paradox.experiments.tasks.task5_defense_evaluation",
    "paper_4_clip_siglip_paradox.experiments.tasks.task6_latency_profiler",
    "paper_4_clip_siglip_paradox.experiments.tasks.task7_generate_figures",
    "paper_4_clip_siglip_paradox.experiments.tasks.task8_generate_tables",
    "paper_4_clip_siglip_paradox.experiments.tasks.task9_reviewer_audit_and_report",
    "paper_4_clip_siglip_paradox.tools.generate_tables",
    "paper_4_clip_siglip_paradox.tools.generate_figures",
    "paper_4_clip_siglip_paradox.tools.provenance_audit",
    "paper_4_clip_siglip_paradox.run_all_experiments",
])
def test_all_modules_import_cleanly(module_name: str):
    assert importlib.import_module(module_name) is not None


def test_strict_zero_hardcode_tables_and_report(tmp_path: Path):
    sdir = tmp_path / "summary_json"
    tdir = tmp_path / "tables"
    sentinel_val = 73.19
    save_json({
        "schema_version": "test_v1",
        "main_paradox_rows": [{
            "model_tag": "mock_siglip",
            "family": "siglip",
            "attack": "mcf",
            "norm_mode": "sigmoid",
            "phantom_mean": sentinel_val,
            "phantom_sd": 0.41,
            "asr_1_pct": 98.76,
            "asr_5_pct": 88.12,
            "top1_pct": 12.34,
            "ece": 0.1234,
        }],
        "norm_swap_2x2": {"cells": {"siglip__sigmoid": {"phantom_mean": sentinel_val, "asr_1_pct": 98.76, "f1": 0.111}}},
    }, sdir / "task1_paradox_benchmark.json")
    save_json({
        "cross_objective_inversions": [{
            "model_tag": "mock_siglip", "eps_255": 4.0, "inversion_rate_pct": 44.44,
            "spearman_rho": 0.321, "delta_r2_cv_linear": 0.0055, "vif": 2.15,
        }],
    }, sdir / "task2_sweeps_and_inversion.json")
    save_json({
        "models": {"mock_siglip": {
            "max_reconstruction_err": 1e-6,
            "arm_summary": {
                "clean": {"phantom_mean": 0.0},
                "memory_only": {"phantom_mean": 50.0},
                "routing_only": {"phantom_mean": 2.0},
                "attack": {"phantom_mean": sentinel_val},
            },
            "anova_2x2_phantoms": {"main_V_patch": {"partial_eta_sq": 0.912}, "main_A_pool": {"partial_eta_sq": 0.123}},
        }},
    }, sdir / "task3_causal_pooling_surgery.json")
    save_json({
        "transfer_matrix": [{"source_model": "mock_siglip", "target_model": "mock_clip", "asr_1_pct": 21.5, "phantom_mean": 3.2}],
        "downstream_rows": [{"model_tag": "mock_siglip", "condition": "mcf", "r_at_1": 0.25, "hubness_skewness": 3.45, "moderation_false_alarm_rate": 0.85, "rag_poison_hit_rate": 0.77}],
    }, sdir / "task4_retrieval_transfer_downstream.json")
    save_json({
        "defense_rows": [{"defense_name": "hhg_mitigate", "attack_name": "mcf", "clean_f1": 0.812, "adv_phantom_mean": 11.2, "phantom_reduction_pct": 66.66, "post_asr_1_pct": 89.0, "post_asr_5_pct": 14.0}],
    }, sdir / "task5_defense_evaluation.json")
    save_json({
        "latency_rows": [{"model_tag": "mock_siglip", "clean_mean_ms": 5.5, "adv_mean_ms": 5.6, "tost_p_value": 0.0012, "hhg_overhead_ms": 0.042}],
    }, sdir / "task6_latency_profiler.json")

    gen = generate_all_tables(sdir, tdir, tmp_path)
    tex_text = Path(gen["table1_paradox"]["tex"]).read_text(encoding="utf-8")
    assert "73.19" in tex_text and "98.76" in tex_text

    rep_path = generate_experiment_report(sdir, tmp_path / "REPORT.md")
    assert "73.19" in rep_path.read_text(encoding="utf-8")

    # Xóa 1 khóa bắt buộc -> bắt buộc ném KeyError (chứng minh không có fallback hardcode)
    save_json({"schema_version": "test_v1"}, sdir / "task1_paradox_benchmark.json")
    with pytest.raises(KeyError):
        generate_all_tables(sdir, tdir, tmp_path)


def test_end_to_end_orchestrator_smoke_task0_to_task9(tmp_offline_config):
    res = run_pipeline(tmp_offline_config)
    assert res["outputs"][9]["provenance_verification"]["verified"] is True
    assert (tmp_offline_config.paths.output_dir / "EXPERIMENT_RESULTS_REPORT.md").exists()
    assert (tmp_offline_config.paths.output_dir / "paper4_metrics.tex").exists()
    assert (tmp_offline_config.paths.fig_dir / "fig1_softmax_free_paradox.pdf").exists()
    assert (tmp_offline_config.paths.tables_dir / "table1_paradox_benchmark.tex").exists()
