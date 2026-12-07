"""
Paper 9 verification suite:
1. Self-contained AST/import check (no cross-imports from other paper_* folders).
2. End-to-end pipeline smoke test covering Pareto sweep, SC-Retention, adaptive attack,
   TTFT latency, provenance manifest, and strict CSV/JSON outputs.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

from paper_9_token_pruning_tradeoff.core.config import load_config
from paper_9_token_pruning_tradeoff.experiments.pipeline import run_paper9_pipeline


def test_p9_self_contained_ast_and_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    forbidden_prefixes = (
        "paper_1_",
        "paper_2_",
        "paper_3_",
        "paper_4_",
        "paper_5_",
        "paper_6_",
        "paper_7_",
        "paper_8_",
        "edge_sec_pro",
    )
    for py_file in root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Cross-import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Cross-import {node.module} in {py_file}"
                )


def test_p9_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    cfg = load_config(
        overrides={
            "output_dir": tmp_path / "p9_out",
            "models": ["llava", "qwen2_vl", "paligemma"],
            "num_samples": 3,
            "image_size": 32,
            "compression_ratios": [0.0, 0.50, 0.75],
            "methods": ["full_token", "fastv", "sc_retention"],
            "steps": 2,
        }
    )
    summary = run_paper9_pipeline(cfg, offline_tiny=True)
    assert len(summary["pareto_rows"]) > 0
    assert (tmp_path / "p9_out" / "tables" / "pareto_tradeoff.csv").exists()
    assert (tmp_path / "p9_out" / "summary.json").exists()
    assert (tmp_path / "p9_out" / "provenance_manifest.json").exists()
    manifest = json.loads((tmp_path / "p9_out" / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "artifacts" in manifest and len(manifest["artifacts"]) >= 2
