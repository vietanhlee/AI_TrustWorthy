# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task7_causal_mechanism
Mục đích: Backward-compatibility shim trỏ sang `task5_causal_mechanism` (cấu trúc 10 task chuẩn Paper 1).
"""

from paper_2_phantom_fabrication.experiments.tasks.task5_causal_mechanism import (
    ALLOWED_ATTACKS,
    ARMS,
    main,
    run_causal_mechanism,
)

__all__ = ["ALLOWED_ATTACKS", "ARMS", "run_causal_mechanism", "main"]

if __name__ == "__main__":
    main()
