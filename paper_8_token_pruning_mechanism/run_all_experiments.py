# -*- coding: utf-8 -*-
"""Master Orchestrator cho Paper 8 (`paper_8_token_pruning_mechanism`)."""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_8_token_pruning_mechanism.core.config import build_common_argparser, config_from_args
from paper_8_token_pruning_mechanism.experiments.pipeline import run_all_p8_tasks


def main() -> None:
    p = build_common_argparser("Paper 8 Master Orchestrator: Dynamic Visual Token Pruning Mechanism")
    run_all_p8_tasks(config_from_args(p.parse_args()))


if __name__ == "__main__":
    main()
