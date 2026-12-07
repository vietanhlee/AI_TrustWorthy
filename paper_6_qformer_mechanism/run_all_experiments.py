# -*- coding: utf-8 -*-
"""Master Orchestrator cho Paper 6 (`paper_6_qformer_mechanism`): Task 0 -> Task 7."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_6_qformer_mechanism.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_6_qformer_mechanism.experiments.pipeline import (
    run_task0_cache,
    run_task1_dynamics,
    run_task2_causal_surgery,
    run_task3_inversion,
    run_task4_generative_pope_chair,
    run_task5_latency,
    run_task6_figures,
    run_task7_tables_and_audit,
)
from paper_6_qformer_mechanism.utils.device import detect_hardware_profile
from paper_6_qformer_mechanism.utils.io_helpers import save_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("Paper6Orchestrator")

TASK_REGISTRY: Dict[int, Dict[str, Any]] = {
    0: {"name": "Task 0: Pre-generate SHA-256 Cache", "fn": run_task0_cache},
    1: {"name": "Task 1: Q-Former Query Rank Collapse & Dynamics", "fn": run_task1_dynamics},
    2: {"name": "Task 2: 2x2 Causal Q-Former Surgery (M_ViT x A_QF)", "fn": run_task2_causal_surgery},
    3: {"name": "Task 3: Cross-Task Telemetry Inversion & Incremental R^2_cv", "fn": run_task3_inversion},
    4: {"name": "Task 4: Generative Cross-Task Transfer (POPE & CHAIR)", "fn": run_task4_generative_pope_chair},
    5: {"name": "Task 5: Edge Latency & Paired TOST Invariance", "fn": run_task5_latency},
    6: {"name": "Task 6: Automated Vector Figures (PDF + PNG)", "fn": run_task6_figures},
    7: {"name": "Task 7: Strict-Provenance Tables, Macros & SHA-256 Audit", "fn": run_task7_tables_and_audit},
}


def run_pipeline(cfg: ExperimentConfig, tasks: Optional[List[int]] = None) -> Dict[str, Any]:
    selected = sorted(tasks) if tasks is not None else sorted(TASK_REGISTRY.keys())
    cfg.paths.ensure_dirs()
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "hardware": detect_hardware_profile(), "config": cfg.to_serializable_dict(), "selected_tasks": selected}
    save_json(manifest, cfg.paths.output_dir / "run_manifest.json")
    outputs, timings = {}, {}
    for tid in selected:
        t0 = time.perf_counter()
        fn: Callable[[ExperimentConfig], Any] = TASK_REGISTRY[tid]["fn"]
        outputs[tid] = fn(cfg)
        timings[f"task_{tid}"] = round(time.perf_counter() - t0, 3)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["timings_sec"] = timings
    save_json(manifest, cfg.paths.output_dir / "run_manifest.json")
    return {"manifest": manifest, "outputs": outputs}


if __name__ == "__main__":
    p = build_common_argparser("Paper 6 Master Orchestrator: Q-Former Mechanistic Breakdown")
    p.add_argument("--tasks", nargs="+", type=int, default=None)
    args = p.parse_args()
    run_pipeline(config_from_args(args), tasks=args.tasks)
