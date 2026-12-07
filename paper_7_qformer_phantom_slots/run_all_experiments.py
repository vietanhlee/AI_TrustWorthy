# -*- coding: utf-8 -*-
"""Master Orchestrator cho Paper 7 (`paper_7_qformer_phantom_slots`)."""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_7_qformer_phantom_slots.core.config import build_common_argparser, config_from_args
from paper_7_qformer_phantom_slots.experiments.pipeline import run_all_p7_tasks


def main() -> None:
    p = build_common_argparser("Paper 7 Master Orchestrator: Q-Former Phantom Slots & Two-Stage Bypass")
    cfg = config_from_args(p.parse_args())
    run_all_p7_tasks(cfg)


if __name__ == "__main__":
    main()
