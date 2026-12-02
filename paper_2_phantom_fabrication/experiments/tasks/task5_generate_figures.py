# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task5_generate_figures
Mục đích: Backward-compatibility shim trỏ sang `task7_generate_figures` (cấu trúc 10 task chuẩn Paper 1).
"""

from paper_2_phantom_fabrication.experiments.tasks.task7_generate_figures import main

if __name__ == "__main__":
    main()
