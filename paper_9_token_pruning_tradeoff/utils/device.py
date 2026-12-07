# -*- coding: utf-8 -*-
"""Tiện ích phần cứng, phát hiện thiết bị và định chuẩn seed cho Paper 8."""

from __future__ import annotations

import os
import platform
import random
from typing import Any, Dict, Optional

import numpy as np
import torch


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """Tự động chọn thiết bị thực thi an toàn (CUDA ưu tiên nếu khả dụng)."""
    if preferred and preferred.lower() != "auto":
        dev = torch.device(preferred)
        if dev.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    """Cố định đồng bộ hạt giống ngẫu nhiên trên Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_hardware_profile(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Thu thập hồ sơ phần cứng phục vụ ghi nhận provenance và tự chỉnh batch size."""
    dev = device or resolve_device()
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(dev),
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "vram_gb": 0.0,
        "recommended_batch_size": 4,
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        info["gpu_name"] = props.name
        info["vram_gb"] = vram_gb
        if vram_gb >= 20.0:
            info["recommended_batch_size"] = 32
        elif vram_gb >= 12.0:
            info["recommended_batch_size"] = 16
        else:
            info["recommended_batch_size"] = 8
    return info


