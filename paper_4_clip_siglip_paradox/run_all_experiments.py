# -*- coding: utf-8 -*-
"""
Master Orchestrator cho Paper 4 (`paper_4_clip_siglip_paradox`):
Điều phối tuần tự Task 0 -> Task 9 với Zero-Hardcode Config, Run Manifest và Timing Log.
"""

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

from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, build_common_argparser, config_from_args
from paper_4_clip_siglip_paradox.experiments.tasks import (
    task0_generate_cache,
    task1_paradox_benchmark,
    task2_sweeps_and_inversion,
    task3_causal_pooling_surgery,
    task4_retrieval_transfer_downstream,
    task5_defense_evaluation,
    task6_latency_profiler,
    task7_generate_figures,
    task8_generate_tables,
    task9_reviewer_audit_and_report,
)
from paper_4_clip_siglip_paradox.utils.device import detect_hardware_profile
from paper_4_clip_siglip_paradox.utils.io_helpers import save_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Paper4Orchestrator")

TASK_REGISTRY: Dict[int, Dict[str, Any]] = {
    0: {"name": "Task 0: Pre-generate SHA-256 Adversarial Cache", "fn": task0_generate_cache.run_task},
    1: {"name": "Task 1: Softmax-Free Paradox & 2x2 Norm Swap", "fn": task1_paradox_benchmark.run_task},
    2: {"name": "Task 2: Budget/Dose Sweeps & Cross-Objective Inversion", "fn": task2_sweeps_and_inversion.run_task},
    3: {"name": "Task 3: 2x2 Causal Pooling Surgery (V_patch x A_pool)", "fn": task3_causal_pooling_surgery.run_task},
    4: {"name": "Task 4: Cross-Arch Transfer, Hubness & Downstream Proxies", "fn": task4_retrieval_transfer_downstream.run_task},
    5: {"name": "Task 5: 9-Defense Suite, ROC & Adaptive Limits", "fn": task5_defense_evaluation.run_task},
    6: {"name": "Task 6: Edge Latency & Paired TOST Equivalence", "fn": task6_latency_profiler.run_task},
    7: {"name": "Task 7: Automated Vector Figures (PDF + PNG 300 DPI)", "fn": task7_generate_figures.run_task},
    8: {"name": "Task 8: Strict-Provenance Tables (.tex/.csv/.md) & Macros", "fn": task8_generate_tables.run_task},
    9: {"name": "Task 9: Reviewer Audit, Report & SHA-256 Provenance", "fn": task9_reviewer_audit_and_report.run_task},
}


def run_pipeline(cfg: ExperimentConfig, tasks: Optional[List[int]] = None) -> Dict[str, Any]:
    """Chạy danh sách task được chỉ định (mặc định toàn bộ Task 0..9) và lưu run_manifest.json."""
    selected = sorted(tasks) if tasks is not None else sorted(TASK_REGISTRY.keys())
    cfg.paths.ensure_dirs()
    manifest_start = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": detect_hardware_profile(),
        "config": cfg.to_serializable_dict(),
        "selected_tasks": selected,
    }
    save_json(manifest_start, cfg.paths.output_dir / "run_manifest.json")

    timings: Dict[str, float] = {}
    outputs: Dict[int, Any] = {}
    for tid in selected:
        if tid not in TASK_REGISTRY:
            raise ValueError(f"Task ID không hợp lệ: {tid}. Hợp lệ: {sorted(TASK_REGISTRY.keys())}")
        entry = TASK_REGISTRY[tid]
        logger.info("Bắt đầu %s", entry["name"])
        t0 = time.perf_counter()
        fn: Callable[[ExperimentConfig], Any] = entry["fn"]
        outputs[tid] = fn(cfg)
        elapsed = round(time.perf_counter() - t0, 3)
        timings[f"task_{tid}"] = elapsed
        logger.info("Hoàn tất %s trong %.2fs", entry["name"], elapsed)

    manifest_end = {
        **manifest_start,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "timings_sec": timings,
    }
    save_json(manifest_end, cfg.paths.output_dir / "run_manifest.json")
    return {"manifest": manifest_end, "outputs": outputs}


def main() -> None:
    parser = build_common_argparser("Paper 4 Master Orchestrator: CLIP vs. SigLIP/SigLIP 2/ALIGN/BLIP")
    parser.add_argument("--tasks", nargs="+", type=int, default=None, help="Danh sách Task ID cần chạy (0..9).")
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_pipeline(cfg, tasks=args.tasks)


if __name__ == "__main__":
    main()
