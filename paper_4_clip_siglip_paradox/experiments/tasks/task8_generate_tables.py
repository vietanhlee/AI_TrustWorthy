# -*- coding: utf-8 -*-
"""Task 8 (Paper 4): Tự động xuất toàn bộ Publication Tables (.tex, .csv, .md) & LaTeX Macros."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.tools.generate_tables import generate_all_tables
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    tables = generate_all_tables(cfg.paths.summary_json_dir, cfg.paths.tables_dir, cfg.paths.output_dir)
    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task8_generate_tables",
        "tables": tables,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task8_tables_manifest.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 8: Generate Strict-Provenance Tables")
    run_task(config_from_args(parser.parse_args()))
