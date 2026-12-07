# -*- coding: utf-8 -*-
"""
Package: paper_2_phantom_fabrication.experiments.tasks
Mục đích: Chứa các CLI tasks độc lập đo đạc từng phần của Paper 2 (Task 0 -> Task 9).
Mỗi task có thể chạy riêng biệt hoặc thông qua Orchestrator run_all_experiments.py.
"""

from .task0_generate_adv_cache import main as run_task0
from .task1_multiseed_benchmark import main as run_task1
from .task2_sensitivity_sweeps import main as run_task2
from .task3_downstream_impact import main as run_task3
from .task4_defense_evaluation import main as run_task4
from .task5_causal_mechanism import main as run_task5
from .task6_latency_profiler import main as run_task6
from .task7_generate_figures import main as run_task7
from .task8_generate_tables import main as run_task8
from .task9_post_run_pipeline import main as run_task9

__all__ = [
    "run_task0",
    "run_task1",
    "run_task2",
    "run_task3",
    "run_task4",
    "run_task5",
    "run_task6",
    "run_task7",
    "run_task8",
    "run_task9",
]
