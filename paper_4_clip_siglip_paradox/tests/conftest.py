# -*- coding: utf-8 -*-
"""Fixtures pytest dùng chung cho toàn bộ test suite Paper 4 (100% offline, CPU-safe)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PAPER4_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PAPER4_DIR.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_4_clip_siglip_paradox.core.adapters import build_tiny_offline_adapter
from paper_4_clip_siglip_paradox.core.config import ExperimentConfig, load_config
from paper_4_clip_siglip_paradox.core.dataset_loader import DatasetBundle, build_synthetic_dataset


@pytest.fixture(scope="session")
def cpu_device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def synthetic_bundle() -> DatasetBundle:
    return build_synthetic_dataset(
        cohort_size=4,
        calibration_size=4,
        image_size=32,
        prompt_template="a photo of a {label}",
        seed=42,
        num_concepts=10,
    )


@pytest.fixture(scope="session")
def tiny_adapters(cpu_device: torch.device):
    return {
        "clip": build_tiny_offline_adapter("clip_b16", "openai/clip-vit-base-patch16", "clip_vit_base_patch16", cpu_device, 32),
        "siglip": build_tiny_offline_adapter("siglip_b16", "google/siglip-base-patch16-224", "siglip_base_patch16_224", cpu_device, 32),
        "siglip2": build_tiny_offline_adapter("siglip2_b16", "google/siglip2-base-patch16-224", "siglip2_base_patch16_224", cpu_device, 32),
        "align": build_tiny_offline_adapter("align_base", "kakaobrain/align-base", "align_base", cpu_device, 32),
        "blip": build_tiny_offline_adapter("blip_itm_coco", "Salesforce/blip-itm-base-coco", "blip_itm_base_coco", cpu_device, 32),
    }


@pytest.fixture()
def tmp_offline_config(tmp_path: Path) -> ExperimentConfig:
    return load_config(
        cli_overrides={
            "paths": {
                "output_dir": str(tmp_path / "outputs"),
                "cache_dir": str(tmp_path / "cache"),
                "fig_dir": str(tmp_path / "fig"),
            },
            "dataset": {
                "dataset_type": "synthetic",
                "cohort_size": 4,
                "calibration_size": 4,
            },
            "models": {
                "primary_models": ["clip_b16", "siglip_b16"],
                "cross_arch_models": ["clip_b16", "siglip_b16", "align_base", "blip_itm_coco"],
                "tiny_offline_image_size": 32,
            },
            "attack": {
                "pgd_steps": 2,
                "seeds": [42, 100],
                "stability_seeds": [42, 100, 2024],
                "default_k_flood": 4,
            },
            "evaluation": {
                "bootstrap_replicates": 100,
                "latency_warmup": 1,
                "latency_runs": 4,
            },
            "tiny_offline": True,
            "device": "cpu",
        }
    )
