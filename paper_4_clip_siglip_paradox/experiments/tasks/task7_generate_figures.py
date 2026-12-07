# -*- coding: utf-8 -*-
"""Task 7 (Paper 4): Tự động xuất toàn bộ Vector Figures (PDF + PNG 300 DPI) không hardcode."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.tools.generate_figures import generate_all_figures
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json


def run_task(cfg: ExperimentConfig) -> Dict[str, Any]:
    figs = generate_all_figures(cfg.paths.summary_json_dir, cfg.paths.fig_dir)
    summary = {
        "schema_version": cfg.evaluation.telemetry_schema_version,
        "task": "task7_generate_figures",
        "figures": figs,
    }
    save_json(summary, cfg.paths.summary_json_dir / "task7_figures_manifest.json")
    return summary


if __name__ == "__main__":
    parser = build_common_argparser("Paper 4 Task 7: Generate Scientific Vector Figures")
    run_task(config_from_args(parser.parse_args()))
