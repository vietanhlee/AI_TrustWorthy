"""
Configuration loader for Paper 9: Edge Compression-Latency-Security Trade-off & SC-Retention.
Zero-hardcode: loads YAML defaults, applies CLI and ENV overrides.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class Paper9Config:
    project_name: str = "paper_9_token_pruning_tradeoff"
    seed: int = 42
    output_dir: Path = field(default_factory=lambda: Path("outputs"))

    models: List[str] = field(default_factory=lambda: ["llava", "qwen2_vl", "paligemma"])
    dataset_name: str = "synthetic_edge"
    num_samples: int = 8
    image_size: int = 32

    eps: float = 8.0 / 255.0
    alpha: float = 2.0 / 255.0
    steps: int = 4
    adaptive_grid_weight: float = 0.5

    compression_ratios: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.50, 0.75, 0.90])
    methods: List[str] = field(
        default_factory=lambda: ["full_token", "fastv", "visionzip", "prumerge", "random", "sc_retention"]
    )
    grid_rows: int = 2
    grid_cols: int = 2
    sc_retention_alpha: float = 0.5

    tost_delta: float = 0.05
    bootstrap_resamples: int = 200
    stat_alpha: float = 0.05


def load_config(
    config_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Paper9Config:
    """Load Paper9Config from YAML, apply ENV and explicit overrides."""
    base_dir = Path(__file__).resolve().parent.parent
    cfg_file = Path(config_path) if config_path else base_dir / "configs" / "default.yaml"

    raw: Dict[str, Any] = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    proj = raw.get("project", {})
    ds_list = raw.get("datasets", [{}])
    ds = ds_list[0] if ds_list else {}
    atk = raw.get("attack", {})
    prn = raw.get("pruning", {})
    st = raw.get("stats", {})

    cfg = Paper9Config(
        project_name=str(proj.get("name", "paper_9_token_pruning_tradeoff")),
        seed=int(os.environ.get("P9_SEED", proj.get("seed", 42))),
        output_dir=Path(os.environ.get("P9_OUTPUT_DIR", proj.get("output_dir", "outputs"))),
        models=list(raw.get("models", ["llava", "qwen2_vl", "paligemma"])),
        dataset_name=str(ds.get("name", "synthetic_edge")),
        num_samples=int(os.environ.get("P9_NUM_SAMPLES", ds.get("num_samples", 8))),
        image_size=int(os.environ.get("P9_IMAGE_SIZE", ds.get("image_size", 32))),
        eps=float(atk.get("eps", 8.0 / 255.0)),
        alpha=float(atk.get("alpha", 2.0 / 255.0)),
        steps=int(atk.get("steps", 4)),
        adaptive_grid_weight=float(atk.get("adaptive_grid_weight", 0.5)),
        compression_ratios=[float(r) for r in prn.get("compression_ratios", [0.0, 0.25, 0.50, 0.75, 0.90])],
        methods=list(prn.get("methods", ["full_token", "fastv", "visionzip", "prumerge", "random", "sc_retention"])),
        grid_rows=int(prn.get("grid_rows", 2)),
        grid_cols=int(prn.get("grid_cols", 2)),
        sc_retention_alpha=float(prn.get("sc_retention_alpha", 0.5)),
        tost_delta=float(st.get("tost_delta", 0.05)),
        bootstrap_resamples=int(st.get("bootstrap_resamples", 200)),
        stat_alpha=float(st.get("alpha", 0.05)),
    )

    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, Path(v) if k == "output_dir" else v)

    return cfg


ExperimentConfig = Paper9Config
