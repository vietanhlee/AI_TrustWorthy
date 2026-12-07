# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.core.model_loader
Mục đích: Single Source of Truth để nạp thống nhất các kiến trúc Detection Transformer
(RT-DETR, RT-DETRv2, D-FINE-S/M, Deformable-DETR) chuẩn production, tránh hardcode
`RTDetrForObjectDetection` gây lỗi khi mở rộng cross-architecture.
"""

from typing import Optional, Union
import torch
from transformers import AutoModelForObjectDetection, RTDetrForObjectDetection

from paper_2_phantom_fabrication.experiments.config import resolve_model_name


def load_detr_family_model(
    model_name: str,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.nn.Module:
    """
    Nạp checkpoint Detection Transformer từ HuggingFace Hub hoặc alias chuẩn Paper 2
    ('r18', 'r50', 'rtdetrv2_r18', 'rtdetrv2_r50', 'dfine_s', 'dfine_m', ...).
    """
    resolved = resolve_model_name(model_name)
    try:
        model = AutoModelForObjectDetection.from_pretrained(resolved)
    except Exception:
        model = RTDetrForObjectDetection.from_pretrained(resolved)

    model.eval()
    if device is not None:
        model = model.to(torch.device(device))
    return model
