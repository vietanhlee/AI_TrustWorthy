# -*- coding: utf-8 -*-
"""Kiểm thử toàn diện offline cho Paper 7."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from paper_7_qformer_phantom_slots.core.config import load_config
from paper_7_qformer_phantom_slots.experiments.pipeline import run_all_p7_tasks

PAPER7_DIR = Path(__file__).resolve().parent.parent


def test_p7_self_contained_ast_and_imports():
    files = [p for p in sorted(PAPER7_DIR.rglob("*.py")) if "__pycache__" not in p.parts]
    assert len(files) >= 10
    forbidden = ("paper_1_", "paper_2_", "paper_3_", "paper_4_", "paper_5_", "paper_6_", "paper_8_", "paper_9_", "edge_sec_pro")
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                for t in [mod, *[a.name for a in node.names]]:
                    assert not any(t.startswith(b) for b in forbidden), f"Import chéo tại {p}: {t}"
    assert importlib.import_module("paper_7_qformer_phantom_slots.run_all_experiments") is not None


def test_p7_end_to_end_pipeline_smoke(tmp_path: Path):
    cfg = load_config(cli_overrides={
        "paths": {"output_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "cache"), "fig_dir": str(tmp_path / "fig")},
        "dataset": {"dataset_type": "synthetic", "cohort_size": 3, "calibration_size": 3},
        "models": {"tiny_offline_image_size": 32, "tiny_offline_num_queries": 8},
        "attack": {"pgd_steps": 2, "seeds": [42], "k_hijack_slots": 2},
        "evaluation": {"bootstrap_replicates": 50},
        "tiny_offline": True,
        "device": "cpu",
    })
    res = run_all_p7_tasks(cfg)
    assert res["provenance_verified"] is True
    assert (cfg.paths.fig_dir / "fig1_split_slot_bypass.pdf").exists()
    assert (cfg.paths.tables_dir / "table1_split_slot_bypass.csv").exists()
