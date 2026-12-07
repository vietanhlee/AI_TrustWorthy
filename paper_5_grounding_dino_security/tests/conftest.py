# -*- coding: utf-8 -*-
"""Fixtures pytest offline cho Paper 5 (tiny HuggingFace Grounding DINO, OWLv2, RT-DETR)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PAPER5_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PAPER5_DIR.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_5_grounding_dino_security.core.adapters import build_tiny_offline_detector
from paper_5_grounding_dino_security.core.config import ExperimentConfig, load_config
from paper_5_grounding_dino_security.core.dataset_loader import (
    OpenVocabDatasetBundle,
    build_synthetic_open_vocab_dataset,
)


@pytest.fixture(scope="session")
def cpu_device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def synthetic_ov_bundle() -> OpenVocabDatasetBundle:
    return build_synthetic_open_vocab_dataset(
        cohort_size=3,
        calibration_size=3,
        image_size=128,
        num_negative=3,
        seed=42,
    )


@pytest.fixture(scope="session")
def tiny_detectors(cpu_device: torch.device):
    return {
        "grounding_dino": build_tiny_offline_detector(
            "grounding_dino_tiny", "IDEA-Research/grounding-dino-tiny", "grounding_dino_tiny", cpu_device, 128
        ),
        "owlv2": build_tiny_offline_detector(
            "owlv2_base", "google/owlv2-base-patch16-ensemble", "owlv2_base_patch16_ensemble", cpu_device, 64
        ),
        "rtdetr": build_tiny_offline_detector(
            "rtdetr_r18", "PekingU/rtdetr_r18vd", "rtdetr_r18vd", cpu_device, 128
        ),
    }


@pytest.fixture()
def tmp_p5_offline_config(tmp_path: Path) -> ExperimentConfig:
    return load_config(
        cli_overrides={
            "paths": {
                "output_dir": str(tmp_path / "outputs"),
                "cache_dir": str(tmp_path / "cache"),
                "fig_dir": str(tmp_path / "fig"),
            },
            "dataset": {
                "dataset_type": "synthetic",
                "cohort_size": 3,
                "calibration_size": 3,
                "num_negative_phrases": 3,
                "prompt_length_grid": [2, 5, 8],
            },
            "models": {
                "primary_model": "grounding_dino_tiny",
                "cross_arch_models": ["grounding_dino_tiny", "owlv2_base", "rtdetr_r18"],
                "tiny_offline_image_size": 128,
            },
            "attack": {
                "pgd_steps": 2,
                "seeds": [42, 100],
                "stability_seeds": [42, 100, 2024],
                "k_bg_encoder": 8,
                "k_dec_queries": 6,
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
