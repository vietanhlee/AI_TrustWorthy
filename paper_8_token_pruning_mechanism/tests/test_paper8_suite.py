# -*- coding: utf-8 -*-
"""Kiểm thử toàn diện offline cho Paper 8 (LLaVA, Qwen2-VL, PaliGemma x 5 pruning methods x 2x2 causal)."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from paper_8_token_pruning_mechanism.core.config import load_config
from paper_8_token_pruning_mechanism.experiments.pipeline import run_all_p8_tasks

PAPER8_DIR = Path(__file__).resolve().parent.parent


def test_p8_self_contained_ast_and_imports():
    files = [p for p in sorted(PAPER8_DIR.rglob("*.py")) if "__pycache__" not in p.parts]
    assert len(files) >= 9
    forbidden = ("paper_1_", "paper_2_", "paper_3_", "paper_4_", "paper_5_", "paper_6_", "paper_7_", "paper_9_", "edge_sec_pro")
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                for t in [mod, *[a.name for a in node.names]]:
                    assert not any(t.startswith(b) for b in forbidden), f"Import chéo tại {p}: {t}"
    assert importlib.import_module("paper_8_token_pruning_mechanism.run_all_experiments") is not None


def test_p8_end_to_end_pipeline_smoke(tmp_path: Path):
    cfg = load_config(cli_overrides={
        "paths": {"output_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "cache"), "fig_dir": str(tmp_path / "fig")},
        "dataset": {"dataset_type": "synthetic", "cohort_size": 3, "calibration_size": 3},
        "attack": {"pgd_steps": 2, "seeds": [42]},
        "evaluation": {"bootstrap_replicates": 50, "latency_warmup": 1, "latency_runs": 4},
        "tiny_offline": True,
        "device": "cpu",
    })
    res = run_all_p8_tasks(cfg)
    assert res["provenance_verified"] is True
    assert len(res["summary"]["causal_2x2"]) == 3
    assert (cfg.paths.fig_dir / "fig1_causal_token_pruning.pdf").exists()
