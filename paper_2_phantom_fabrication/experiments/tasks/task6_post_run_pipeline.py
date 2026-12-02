# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task6_post_run_pipeline
Mục đích: Backward-compatibility shim trỏ sang `task9_post_run_pipeline` (cấu trúc 10 task chuẩn Paper 1).
"""

from paper_2_phantom_fabrication.experiments.tasks.task9_post_run_pipeline import main

if __name__ == "__main__":
    main()
