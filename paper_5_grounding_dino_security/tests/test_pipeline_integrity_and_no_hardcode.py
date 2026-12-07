# -*- coding: utf-8 -*-
"""
Kiểm định toàn vẹn sản xuất cho Paper 5:
  1. AST Syntax, Import Integrity & Self-Contained check (0% import chéo sang Paper 1..4 / edge_sec_pro).
  2. Strict Anti-Hardcode Test trên generate_tables & provenance_audit (ép KeyError khi thiếu khóa).
  3. End-to-End Dry-Run Orchestrator Smoke Test trọn bộ Task 0 -> Task 9 trên tmp_path.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import List

import pytest

from paper_5_grounding_dino_security.run_all_experiments import run_pipeline
from paper_5_grounding_dino_security.tools.generate_tables import generate_all_tables
from paper_5_grounding_dino_security.tools.provenance_audit import generate_experiment_report
from paper_5_grounding_dino_security.utils.io_helpers import save_json

PAPER5_DIR = Path(__file__).resolve().parent.parent


def _iter_python_files() -> List[Path]:
    return [p for p in sorted(PAPER5_DIR.rglob("*.py")) if "__pycache__" not in p.parts]


def test_all_python_files_parse_cleanly_and_self_contained():
    files = _iter_python_files()
    assert len(files) >= 27
    forbidden = ("paper_1_", "paper_2_", "paper_3_", "paper_4_", "edge_sec_pro")
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for target in [mod, *names]:
                    for bad in forbidden:
                        assert not target.startswith(bad), f"Vi phạm self-contained tại {path}: import {target}"


@pytest.mark.parametrize("module_name", [
    "paper_5_grounding_dino_security.core.config",
    "paper_5_grounding_dino_security.core.coco_gt",
    "paper_5_grounding_dino_security.core.matcher",
    "paper_5_grounding_dino_security.core.dataset_loader",
    "paper_5_grounding_dino_security.core.adapters",
    "paper_5_grounding_dino_security.core.causal_3way_surgery",
    "paper_5_grounding_dino_security.core.geometry_telemetry",
    "paper_5_grounding_dino_security.core.adv_cache",
    "paper_5_grounding_dino_security.core.downstream_proxies",
    "paper_5_grounding_dino_security.attacks.open_vocab_attacks",
    "paper_5_grounding_dino_security.defenses.rtc_ssqd_filter",
    "paper_5_grounding_dino_security.utils.device",
    "paper_5_grounding_dino_security.utils.io_helpers",
    "paper_5_grounding_dino_security.utils.stats",
    "paper_5_grounding_dino_security.experiments.runner_helpers",
    "paper_5_grounding_dino_security.experiments.tasks.task0_generate_cache",
    "paper_5_grounding_dino_security.experiments.tasks.task1_fabrication_benchmark",
    "paper_5_grounding_dino_security.experiments.tasks.task2_causal_3way_surgery",
    "paper_5_grounding_dino_security.experiments.tasks.task3_prompt_and_budget_sweeps",
    "paper_5_grounding_dino_security.experiments.tasks.task4_cross_architecture_downstream",
    "paper_5_grounding_dino_security.experiments.tasks.task5_defense_evaluation",
    "paper_5_grounding_dino_security.experiments.tasks.task6_latency_profiler",
    "paper_5_grounding_dino_security.experiments.tasks.task7_generate_figures",
    "paper_5_grounding_dino_security.experiments.tasks.task8_generate_tables",
    "paper_5_grounding_dino_security.experiments.tasks.task9_reviewer_audit_and_report",
    "paper_5_grounding_dino_security.tools.generate_tables",
    "paper_5_grounding_dino_security.tools.generate_figures",
    "paper_5_grounding_dino_security.tools.provenance_audit",
    "paper_5_grounding_dino_security.run_all_experiments",
])
def test_all_p5_modules_import_cleanly(module_name: str):
    assert importlib.import_module(module_name) is not None


def test_p5_strict_zero_hardcode_tables_and_report(tmp_path: Path):
    sdir = tmp_path / "summary_json"
    tdir = tmp_path / "tables"
    sentinel = 41.82
    save_json({
        "schema_version": "p5_test",
        "benchmark_rows": [{
            "regime": "mixed_pos_neg", "attack": "lgs_fab",
            "phantom_mean": sentinel, "phantom_sd": 0.33,
            "asr_1_pct": 99.5, "asr_10_pct": 87.2, "map_50": 4.21, "text_contamination_drift": 0.4421,
        }],
    }, sdir / "task1_fabrication_benchmark.json")
    save_json({
        "arm_summary": {
            "000": {"description": "Clean", "phantom_mean": 0.0, "asr_1_pct": 0.0, "precision_mean": 90.0},
            "010": {"description": "TextContam", "phantom_mean": 11.4, "asr_1_pct": 75.0, "precision_mean": 30.0},
        },
        "anova_3way_phantoms": {"effects": {
            "main_M_V": {"partial_eta_sq": 0.811},
            "main_M_T": {"partial_eta_sq": 0.422},
            "main_Q": {"partial_eta_sq": 0.193},
        }},
    }, sdir / "task2_causal_3way_surgery.json")
    save_json({
        "cross_objective_inversions": [{
            "eps_255": 8.0, "inversion_rate_pct": 55.55, "spearman_rho": 0.21, "delta_r2_cv_linear": 0.004, "vif": 2.4,
        }],
    }, sdir / "task3_prompt_and_budget_sweeps.json")
    save_json({
        "cross_arch_rows": [{
            "model_tag": "gd_tiny", "family": "grounding_dino", "has_bidirectional_enhancer": True,
            "phantom_mean": sentinel, "asr_1_pct": 99.5, "false_hazard_rate_pct": 96.0, "false_aeb_rate_pct": 64.0,
        }],
        "transfer_matrix": [{"source_model": "gd_tiny", "target_model": "owlv2", "asr_1_pct": 12.0, "phantom_mean": 1.1}],
    }, sdir / "task4_cross_architecture_downstream.json")
    save_json({
        "defense_rows": [{
            "defense_name": "rtc_ssqd_proposed", "attack_name": "lgs_fab", "clean_f1": 81.2,
            "adv_phantom_mean": 5.4, "phantom_reduction_pct": 87.1, "post_asr_1_pct": 78.0, "post_asr_10_pct": 9.5,
        }],
    }, sdir / "task5_defense_evaluation.json")
    save_json({
        "latency_rows": [{
            "model_tag": "gd_tiny", "clean_mean_ms": 22.1, "adv_mean_ms": 22.3, "tost_p_value": 0.002, "rtc_ssqd_overhead_ms": 0.09,
        }],
    }, sdir / "task6_latency_profiler.json")

    gen = generate_all_tables(sdir, tdir, tmp_path)
    assert "41.82" in Path(gen["table1_fabrication"]["tex"]).read_text(encoding="utf-8")
    assert "0.422" in Path(gen["latex_macros"]).read_text(encoding="utf-8")

    rep = generate_experiment_report(sdir, tmp_path / "REPORT.md")
    assert "41.82" in rep.read_text(encoding="utf-8")

    # Xóa trường bắt buộc -> bắt buộc ném KeyError
    save_json({"schema_version": "p5_test"}, sdir / "task1_fabrication_benchmark.json")
    with pytest.raises(KeyError):
        generate_all_tables(sdir, tdir, tmp_path)


def test_p5_end_to_end_orchestrator_smoke_task0_to_task9(tmp_p5_offline_config):
    res = run_pipeline(tmp_p5_offline_config)
    assert res["outputs"][9]["provenance_verification"]["verified"] is True
    assert (tmp_p5_offline_config.paths.output_dir / "EXPERIMENT_RESULTS_REPORT.md").exists()
    assert (tmp_p5_offline_config.paths.output_dir / "paper5_metrics.tex").exists()
    assert (tmp_p5_offline_config.paths.fig_dir / "fig2_causal_3way_surgery.pdf").exists()
    assert (tmp_p5_offline_config.paths.tables_dir / "table2_causal_3way_surgery.tex").exists()
