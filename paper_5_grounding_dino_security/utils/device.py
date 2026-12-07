# -*- coding: utf-8 -*-
"""Tiện ích phần cứng và định chuẩn seed độc lập cho Paper 5."""

from __future__ import annotations

import os
import platform
import random
from typing import Any, Dict, Optional

import numpy as np
import torch


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    if preferred and preferred.lower() != "auto":
        dev = torch.device(preferred)
        if dev.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_hardware_profile(device: Optional[torch.device] = None) -> Dict[str, Any]:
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
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info
