# -*- coding: utf-8 -*-
"""
Package: paper_2_phantom_fabrication.experiments
Bộ điều phối, cấu hình tập trung, engines và tasks thực nghiệm cho Paper 2:
  "Adversarial Object Fabrication in Real-Time Detection Transformers"

Sử dụng lazy-export (PEP 562 __getattr__) cho các mô-đun nặng nhằm tránh tuyệt đối
circular import giữa `experiments.config` và `core.coco_gt` / `core.adv_cache`.
"""

from typing import Any

from .config import (
    get_adv_cache_dir,
    get_fig_dir,
    get_model_name,
    get_model_tag,
    get_outputs_dir,
    get_raw_csv_dir,
    get_summary_json_dir,
    get_tables_dir,
    resolve_model_name,
    update_experiment_paths,
)

__all__ = [
    "get_adv_cache_dir",
    "get_fig_dir",
    "get_model_name",
    "get_model_tag",
    "get_outputs_dir",
    "get_raw_csv_dir",
    "get_summary_json_dir",
    "get_tables_dir",
    "resolve_model_name",
    "update_experiment_paths",
    "get_cohort_dataloader",
    "run_streaming_condition_eval",
    "run_stage_1_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in ("get_cohort_dataloader", "run_streaming_condition_eval"):
        from . import streaming_evaluator
        return getattr(streaming_evaluator, name)
    if name == "run_stage_1_benchmark":
        from .stage1_benchmark import run_stage_1_benchmark
        return run_stage_1_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
